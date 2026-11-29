#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <vector>

using I64 = std::int64_t;
using I32 = std::int32_t;
constexpr int MaxSeeds = 25;

extern "C" I64 build_postings(int playlists, int songs, int prefix, const I64* offsets,
    const I32* keys, const std::uint8_t* keep, I64* pointer, I32* posting) {
    auto end = [&](int p) { return prefix ? std::min(offsets[p + 1], offsets[p] + prefix) : offsets[p + 1]; };
    std::fill(pointer, pointer + songs + 1, 0);
    for (int p = 0; p < playlists; ++p) {
        if (!keep[p]) continue;
        for (I64 j = offsets[p]; j < end(p); ++j) ++pointer[keys[j] + 1];
    }
    std::partial_sum(pointer, pointer + songs + 1, pointer);
    std::vector<I64> next(pointer, pointer + songs);
    for (int p = 0; p < playlists; ++p) {
        if (!keep[p]) continue;
        for (I64 j = offsets[p]; j < end(p); ++j) posting[next[keys[j]]++] = p;
    }
    return pointer[songs];
}

struct Neighbour {
    int playlist;
    int last;
    float score;
    bool exact;
};

struct Vote {
    float score = 0.0f;
    float exact_weight = 0.0f;
    float strongest = 0.0f;
    float closest = 0.0f;
    float support = 0.0f;
};

static int seed_hit(const std::array<I32, MaxSeeds>& seeds, int n, int key) {
    for (int i = 0; i < n; ++i) if (seeds[i] == key) return i;
    return -1;
}

static Neighbour compare(int p, int n, bool random, bool same_title, const I32* seed_ids,
    const std::array<I32, MaxSeeds>& seed_keys, const std::array<float, MaxSeeds>& idf,
    float total_idf, int len, const I32* tracks, const I32* keys) {
    if (n == 1) {
        const bool matched = same_title && len > 1 && keys[0] == seed_keys[0];
        return {p, 0, matched ? (tracks[0] == seed_ids[0] ? 1.0f : 0.92f) : 0.0f, matched};
    }
    const int limit = random ? len : std::min(len, n + 7);
    unsigned found = 0;
    int same_slot = 0, exact_track = 0, last = -1;
    float overlap_idf = 0.0f;
    std::array<int, MaxSeeds> best_order{};
    for (int j = 0; j < limit; ++j) {
        const int i = seed_hit(seed_keys, n, keys[j]);
        if (i < 0) continue;
        const unsigned bit = 1u << i;
        if (!(found & bit)) {
            overlap_idf += idf[i];
            exact_track += tracks[j] == seed_ids[i];
            found |= bit;
        }
        if (j == i) ++same_slot;
        last = j;
        if (!random) {
            const int prior = i == 0 ? 0 : *std::max_element(best_order.begin(), best_order.begin() + i);
            best_order[i] = std::max(best_order[i], 1 + prior);
        }
    }
    const float overlap = float(__builtin_popcount(found)) / n;
    const float ordered = float(*std::max_element(best_order.begin(), best_order.begin() + n)) / n;
    const float rare = overlap_idf / total_idf;
    const float title_bonus = same_title ? 0.035f : 0.0f;
    const float score = random ? 0.70f * overlap + 0.30f * rare :
        0.38f * overlap + 0.14f * rare + 0.24f * ordered + 0.18f * same_slot / n + 0.06f * exact_track / n;
    const bool exact = random ? overlap >= 1.0f : same_slot == n;
    return {p, last, std::min(1.0f, score + title_bonus), exact};
}

extern "C" void retrieve_neighbours(int threads, int playlists, int queries, int width,
    const I64* offsets, const I32* tracks, const I32* keys, const I32* playlist_titles,
    const I32* catalog_key, const I64* full_ptr, const I32* full_index,
    const I64* early_ptr, const I32* early_index, const I64* seed_ptr, const I32* seed_tracks,
    const I32* query_titles, const std::uint8_t* scenario, I32* output_idx, float* output_score,
    float* confidence, int* exact_matches, float* diagnostics) {
    #pragma omp parallel num_threads(threads)
    {
        std::vector<int> seen(playlists, 0);
        std::vector<Neighbour> neighbours;
        std::unordered_map<int, Vote> votes;
        std::vector<std::pair<int, Vote>> ranked;
        #pragma omp for schedule(dynamic, 8)
        for (int q = 0; q < queries; ++q) {
            const int n = seed_ptr[q + 1] - seed_ptr[q];
            if (!n || n > MaxSeeds || (n == 1 && query_titles[q] < 0)) continue;
            const bool random = scenario[q] == 5;
            const I64* ptr = random ? full_ptr : early_ptr;
            const I32* idx = random ? full_index : early_index;
            const I32* visible = seed_tracks + seed_ptr[q];
            std::array<I32, MaxSeeds> seed_keys{};
            std::array<float, MaxSeeds> idf{};
            std::array<int, MaxSeeds> order{};
            float total_idf = 0.0f;
            for (int i = 0; i < n; ++i) {
                const auto key = catalog_key[visible[i]];
                seed_keys[i] = key;
                idf[i] = std::log((playlists + 1.0f) / (2.0f + full_ptr[key + 1] - full_ptr[key]));
                idf[i] = std::max(1.0f, idf[i]);
                total_idf += idf[i];
                order[i] = i;
            }
            std::sort(order.begin(), order.begin() + n, [&](int a, int b) {
                const auto ia = seed_keys[a], ib = seed_keys[b];
                const auto da = ptr[ia + 1] - ptr[ia], db = ptr[ib + 1] - ptr[ib];
                return std::pair(da == 0 ? INT64_MAX : da, a) < std::pair(db == 0 ? INT64_MAX : db, b);
            });
            neighbours.clear();
            float best = 0.0f;
            int exact = 0;
            const int anchors = std::min(n, random ? 7 : 5);
            for (int a = 0; a < anchors; ++a) {
                const auto key = seed_keys[order[a]];
                if (a > 0 && n > 1 && ptr[key + 1] - ptr[key] > 9000) break;
                for (I64 j = ptr[key]; j < ptr[key + 1]; ++j) {
                    const int p = idx[j];
                    if (seen[p] == q + 1) continue;
                    seen[p] = q + 1;
                    const int len = offsets[p + 1] - offsets[p];
                    const bool same_title = query_titles[q] >= 0 && query_titles[q] == playlist_titles[p];
                    if (len <= std::max(1, n / 2) || (n == 1 && !same_title)) continue;
                    const auto match = compare(p, n, random, same_title, visible, seed_keys, idf,
                        total_idf, len, tracks + offsets[p], keys + offsets[p]);
                    if (match.score < (random ? 0.54f : 0.68f)) continue;
                    neighbours.push_back(match);
                    best = std::max(best, match.score);
                    exact += match.exact;
                }
            }
            if (neighbours.empty()) continue;
            confidence[q] = best;
            exact_matches[q] = exact;
            const int length = std::min(60, int(neighbours.size()));
            std::partial_sort(neighbours.begin(), neighbours.begin() + length, neighbours.end(),
                [](const auto& a, const auto& b) {
                    return a.score != b.score ? a.score > b.score : a.playlist < b.playlist;
                });
            votes.clear();
            for (int j = 0; j < length; ++j) {
                const auto& k = neighbours[j];
                if (k.score < best - 0.17f) break;
                const int count = offsets[k.playlist + 1] - offsets[k.playlist];
                const auto* neighbour_tracks = tracks + offsets[k.playlist];
                const auto* neighbour_keys = keys + offsets[k.playlist];
                const float weight = std::pow(k.score / best, 15.0f) / std::pow(std::max(24, count) / 24.0f, 0.20f);
                int last = -25;
                int next = 0;
                for (int i = 0; i < count; ++i) {
                    if (seed_hit(seed_keys, n, neighbour_keys[i]) >= 0) {
                        last = i;
                        continue;
                    }
                    float locality;
                    if (random) {
                        if (next <= i) {
                            next = i + 1;
                            while (next < count && seed_hit(seed_keys, n, neighbour_keys[next]) < 0) ++next;
                        }
                        locality = 0.84f + 0.16f / (1 + std::min(i - last, next - i));
                    } else {
                        const float distance = std::max(0, i - k.last - 1);
                        locality = (i <= k.last && k.exact) ? 0.50f : 0.68f + 0.32f / (1.0f + distance / 18.0f);
                    }
                    Vote& vote = votes[neighbour_tracks[i]];
                    vote.score += weight * locality;
                    vote.exact_weight += k.exact ? weight * locality : 0.0f;
                    vote.strongest = std::max(vote.strongest, k.score);
                    vote.closest = std::max(vote.closest, locality);
                    vote.support += 1.0f;
                }
            }
            ranked.assign(votes.begin(), votes.end());
            const int amount = std::min(width, int(ranked.size()));
            std::partial_sort(ranked.begin(), ranked.begin() + amount, ranked.end(), [](const auto& a, const auto& b) {
                return a.second.score != b.second.score ? a.second.score > b.second.score : a.first < b.first;
            });
            for (int i = 0; i < amount; ++i) {
                const I64 offset = I64(q) * width + i;
                const Vote& vote = ranked[i].second;
                output_idx[offset] = ranked[i].first;
                output_score[offset] = vote.score;
                float* features = diagnostics + 4 * offset;
                features[0] = vote.exact_weight;
                features[1] = vote.strongest;
                features[2] = vote.closest;
                features[3] = vote.support;
            }
        }
    }
}
