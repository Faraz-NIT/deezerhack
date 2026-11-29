#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
struct Edge {
    int track;
    float score;
};

bool higher(const Edge &a, const Edge &b) {
    if (a.score != b.score) return a.score > b.score;
    return a.track < b.track;
}

void top(std::vector<Edge> &edges, int cap) {
    if (int(edges.size()) > cap) {
        std::nth_element(edges.begin(), edges.begin() + cap, edges.end(), higher);
        edges.resize(cap);
    }
    std::sort(edges.begin(), edges.end(), higher);
}

struct Evidence {
    float strength = 0;
    int sources = 0;
};

struct Index {
    const int64_t *playlist_ptr;
    const int *tracks;
    std::vector<int> ptr;
    std::vector<int> interactions;
    std::vector<int> parents;
    std::vector<float> regularizer;
    std::vector<float> playlist_weight;

    Index(int item_count, int playlist_count, const int64_t *pl_ptr, const int *ids, const uint8_t *keep)
        : playlist_ptr(pl_ptr), tracks(ids), ptr(item_count + 1), parents(pl_ptr[playlist_count]),
          regularizer(item_count), playlist_weight(playlist_count) {
        for (int playlist = 0; playlist < playlist_count; ++playlist) {
            if (!keep[playlist]) continue;
            int start = pl_ptr[playlist], stop = pl_ptr[playlist + 1];
            playlist_weight[playlist] = std::pow(1.f + (stop - start) / 40.f, -.45f);
            for (int pos = start; pos < stop; ++pos) ++ptr[ids[pos] + 1];
        }
        for (int item = 0; item < item_count; ++item) {
            regularizer[item] = std::pow(4.f + ptr[item + 1], -.36f);
            ptr[item + 1] += ptr[item];
        }
        auto insertion = ptr;
        interactions.resize(ptr.back());
        for (int playlist = 0; playlist < playlist_count; ++playlist) {
            if (!keep[playlist]) continue;
            for (int64_t pos = pl_ptr[playlist]; pos < pl_ptr[playlist + 1]; ++pos) {
                interactions[insertion[ids[pos]]++] = int(pos);
                parents[pos] = playlist;
            }
        }
    }

    std::vector<Edge> edges(int track, int cap, int window) const {
        int lo = ptr[track], size = ptr[track + 1] - lo;
        int samples = std::min(280, size);
        std::unordered_map<int, float> seen;
        seen.reserve(std::min(4096, samples * 22));
        for (int i = 0; i < samples; ++i) {
            int off = int((int64_t(2 * i + 1) * size) / (2 * samples));
            int pos = interactions[lo + off], owner = parents[pos];
            int begin = std::max(int(playlist_ptr[owner]), pos - window);
            int end = std::min(int(playlist_ptr[owner + 1]), pos + window + 1);
            for (int pos2 = begin; pos2 < end; ++pos2) {
                int other = tracks[pos2];
                if (other == track) continue;
                int distance = std::abs(pos - pos2);
                float decay = 1.f / (1.f + .11f * distance);
                seen[other] += playlist_weight[owner] * decay;
            }
        }
        std::vector<Edge> result;
        result.reserve(seen.size());
        for (const auto &[other, strength] : seen) {
            result.push_back({other, strength * regularizer[other]});
        }
        top(result, cap);
        result.shrink_to_fit();
        if (!result.empty()) {
            float norm = result[0].score;
            for (auto &edge : result) edge.score /= norm;
        }
        return result;
    }
};

struct Neighbors {
    std::vector<std::vector<Edge>> values;
    std::unordered_map<int, int> positions;

    Neighbors(const Index &index, int threads, std::vector<int> tracks, int cap, int window) {
        std::sort(tracks.begin(), tracks.end());
        tracks.erase(std::unique(tracks.begin(), tracks.end()), tracks.end());
        values.resize(tracks.size());
        positions.reserve(tracks.size());
        for (int i = 0; i < int(tracks.size()); ++i) positions.emplace(tracks[i], i);
        std::fprintf(stderr, "Building %zu sparse rows with window %d\n", tracks.size(), window);
        #pragma omp parallel for num_threads(threads) schedule(dynamic, 24)
        for (int i = 0; i < int(tracks.size()); ++i) values[i] = index.edges(tracks[i], cap, window);
    }

    const std::vector<Edge> &get(int track) const { return values[positions.at(track)]; }
};

std::vector<Edge> summarize(const std::unordered_map<int, Evidence> &input, int cap, float agree) {
    std::vector<Edge> top_edges;
    top_edges.reserve(input.size());
    for (const auto &[track, evidence] : input) {
        if (evidence.sources <= 0) continue;
        float confidence = 1.f + agree * std::log(float(evidence.sources));
        top_edges.push_back({track, evidence.strength * confidence});
    }
    top(top_edges, cap);
    return top_edges;
}

std::vector<int> visible_tracks(const int *lo, const int *hi) {
    std::vector<int> unique;
    for (; lo != hi; ++lo) {
        if (std::find(unique.begin(), unique.end(), *lo) == unique.end()) unique.push_back(*lo);
    }
    return unique;
}
}

extern "C" void higher_order_retrieve(
    int item_count, int playlist_count, int query_count, int width, int threads,
    const int64_t *pl_ptr, const int *tracks, const uint8_t *keep,
    const int64_t *seed_ptr, const int *seeds, const uint8_t *scenarios,
    int *out_ids, float *out_scores
) {
    Index index(item_count, playlist_count, pl_ptr, tracks, keep);
    const Neighbors one(index, threads, {seeds, seeds + seed_ptr[query_count]}, 86, 25);
    std::vector<std::vector<Edge>> direct(query_count), bridges(query_count);
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 24)
    for (int row = 0; row < query_count; ++row) {
        auto seed = visible_tracks(seeds + seed_ptr[row], seeds + seed_ptr[row + 1]);
        std::unordered_map<int, Evidence> evidence;
        evidence.reserve(seed.size() * 50);
        for (int i = 0; i < int(seed.size()); ++i) {
            int item = seed[i];
            float weight = std::pow(index.regularizer[item], .40f);
            if (scenarios[row] != 5) weight *= std::pow(.95f, int(seed.size()) - 1 - i);
            for (const auto &edge : one.get(item)) {
                auto &ev = evidence[edge.track];
                ev.strength += weight * edge.score;
                ++ev.sources;
            }
        }
        for (int item : seed) evidence.erase(item);
        direct[row] = summarize(evidence, width * 2, .32f);
        bridges[row] = summarize(evidence, 25, .65f);
    }
    std::vector<int> bridge_ids;
    bridge_ids.reserve(query_count * 25);
    for (const auto &row : bridges) for (const auto &bridge : row) bridge_ids.push_back(bridge.track);
    const Neighbors two(index, threads, std::move(bridge_ids), 56, 38);
    const float mixes[] = {0.f, .32f, .62f};
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 16)
    for (int row = 0; row < query_count; ++row) {
        if (bridges[row].empty()) continue;
        std::unordered_map<int, Evidence> evidence;
        evidence.reserve(800);
        for (const auto &bridge : bridges[row]) {
            float strength = (bridge.score / bridges[row][0].score) * std::pow(index.regularizer[bridge.track], .60f);
            for (const auto &edge : two.get(bridge.track)) {
                auto &ev = evidence[edge.track];
                ev.strength += strength * edge.score;
                ++ev.sources;
            }
        }
        for (int64_t p = seed_ptr[row]; p < seed_ptr[row + 1]; ++p) evidence.erase(seeds[p]);
        auto indirect = summarize(evidence, width * 2, .18f);
        std::unordered_map<int, std::pair<float, float>> combined;
        combined.reserve(width * 3);
        for (auto edge : direct[row]) combined[edge.track].first = edge.score / direct[row][0].score;
        for (auto edge : indirect) combined[edge.track].second = edge.score / indirect[0].score;
        for (int version = 0; version < 3; ++version) {
            float mix = mixes[version];
            std::vector<Edge> candidates;
            candidates.reserve(combined.size());
            for (const auto &[track, pair] : combined) {
                float strength = (1 - mix) * pair.first + mix * pair.second;
                if (strength > 0) candidates.push_back({track, strength});
            }
            top(candidates, width);
            for (int i = 0; i < int(candidates.size()); ++i) {
                auto offset = (version * query_count + row) * width + i;
                out_ids[offset] = candidates[i].track;
                out_scores[offset] = candidates[i].score;
            }
        }
    }
}
