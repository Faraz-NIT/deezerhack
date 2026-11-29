#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

namespace {
constexpr int COHORTS = 8;
constexpr int SEED_HEAD = 112;

struct RankedTrack {
    int id;
    float value;
};

bool better(const RankedTrack &a, const RankedTrack &b) {
    return a.value != b.value ? a.value > b.value : a.id < b.id;
}

void truncate(std::vector<RankedTrack> &row, int size) {
    if (int(row.size()) > size) {
        std::nth_element(row.begin(), row.begin()+size, row.end(), better);
        row.resize(size);
    }
    std::sort(row.begin(), row.end(), better);
    row.shrink_to_fit();
}

struct Index {
    std::vector<int> row_ptr, items, post_ptr, lists;
    std::vector<float> prior;
    int train_playlists = 0;

    Index(int item_count, int n, const int64_t *old, const int *tracks, const int16_t *theme)
        : row_ptr(n+1), post_ptr(item_count+1), prior(item_count) {
        std::vector<int> row;
        items.reserve(old[n]);
        for (int i = 0; i < n; ++i) {
            if (theme[i] >= 0) {
                ++train_playlists;
                row.assign(tracks+old[i], tracks+old[i+1]);
                std::sort(row.begin(), row.end());
                row.erase(std::unique(row.begin(), row.end()), row.end());
                for (int item : row) ++post_ptr[item+1];
                items.insert(items.end(), row.begin(), row.end());
            }
            row_ptr[i+1] = int(items.size());
        }
        for (int item = 0; item < item_count; ++item) {
            prior[item] = std::pow(5.f+post_ptr[item+1], -.2f);
            post_ptr[item+1] += post_ptr[item];
        }
        lists.resize(items.size());
        auto next = post_ptr;
        for (int i = 0; i < n; ++i) {
            for (int j = row_ptr[i]; j < row_ptr[i+1]; ++j) lists[next[items[j]]++] = i;
        }
    }
};

struct Counts {
    uint16_t total = 0;
    std::array<uint16_t,COHORTS> side{};
};

struct SeedResult {
    std::vector<RankedTrack> global;
    std::array<std::vector<RankedTrack>,COHORTS> local;
};
}

extern "C" int cohort_track_candidates(
    int tracks_count, int eligible_targets, int playlists_count, int queries, int threads, int cap, int width, float shrinkage,
    const int64_t *train_ptr, const int *tracks, const int16_t *themes,
    const int64_t *visible_ptr, const int *visible, const int16_t *modes, const float *mode_weights,
    int *ids, float *scores, int64_t *audit
) {
    const Index index(tracks_count, playlists_count, train_ptr, tracks, themes);
    std::vector<int> which_seed(tracks_count, -1), unique;
    std::vector<uint16_t> requested;
    for (int q = 0; q < queries; ++q) {
        uint16_t mask = uint16_t((1u << modes[2*q]) | (1u << modes[2*q+1]));
        for (int at = visible_ptr[q]; at < visible_ptr[q+1]; ++at) {
            int tr = visible[at];
            if (which_seed[tr] < 0) {
                which_seed[tr] = int(unique.size());
                unique.push_back(tr);
                requested.push_back(mask);
            } else {
                requested[which_seed[tr]] |= mask;
            }
        }
    }
    std::vector<SeedResult> results(unique.size());
    std::fprintf(stderr, "Indexed %zu binary track/playlist links and %zu unique visible seed tracks\n",
                 index.items.size(), unique.size());
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 32)
    for (int i = 0; i < int(unique.size()); ++i) {
        int seed = unique[i];
        int start = index.post_ptr[seed], total = index.post_ptr[seed+1]-start;
        int selected = std::min(total, cap);
        if (!selected) continue;
        std::unordered_map<int, Counts> counts;
        counts.reserve(std::min(10000, selected*30));
        std::array<int,COHORTS> denominator{};
        for (int j = 0; j < selected; ++j) {
            int offset = int((int64_t(2*j+1)*total)/(2*selected));
            int playlist = index.lists[start+offset];
            int cluster = themes[playlist];
            ++denominator[cluster];
            for (int k = index.row_ptr[playlist]; k < index.row_ptr[playlist+1]; ++k) {
                int other = index.items[k];
                if (other == seed || other >= eligible_targets) continue;
                auto &c = counts[other];
                ++c.total;
                if (requested[i] & (1u << cluster)) ++c.side[cluster];
            }
        }
        auto &out = results[i];
        for (const auto &[target, rec] : counts) {
            float prob = float(rec.total)/selected;
            float popularity = index.prior[target];
            out.global.push_back({target, prob*popularity});
            for (int g = 0; g < COHORTS; ++g) {
                if (!(requested[i] & (1u << g)) || !denominator[g]) continue;
                float mean = (rec.side[g]+shrinkage*prob)/(denominator[g]+shrinkage);
                out.local[g].push_back({target, mean*popularity});
            }
        }
        truncate(out.global, SEED_HEAD);
        for (auto &row : out.local) if (!row.empty()) truncate(row, SEED_HEAD);
    }
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 32)
    for (int q = 0; q < queries; ++q) {
        std::array<std::unordered_map<int,float>,2> sums;
        for (int at = visible_ptr[q]; at < visible_ptr[q+1]; ++at) {
            int seed = visible[at];
            const auto &neighborhood = results[which_seed[seed]];
            float weight = std::sqrt(index.prior[seed]);
            for (const auto &item : neighborhood.global) sums[0][item.id] += weight*item.value;
            for (int k = 0; k < 2; ++k) {
                const auto &local = neighborhood.local[modes[2*q+k]];
                const auto &use = local.empty() ? neighborhood.global : local;
                const float influence = weight*mode_weights[2*q+k];
                for (const auto &item : use) sums[1][item.id] += influence*item.value;
            }
        }
        for (int b = 0; b < 2; ++b) {
            for (int at = visible_ptr[q]; at < visible_ptr[q+1]; ++at) sums[b].erase(visible[at]);
            std::vector<RankedTrack> proposals;
            proposals.reserve(sums[b].size());
            for (const auto &[track, score] : sums[b]) proposals.push_back({track,score});
            truncate(proposals, width);
            for (int p = 0; p < int(proposals.size()); ++p) {
                auto point = (int64_t(b)*queries+q)*width+p;
                ids[point] = proposals[p].id;
                scores[point] = proposals[p].value;
            }
        }
    }
    audit[0] = index.train_playlists;
    audit[1] = int64_t(index.items.size());
    audit[2] = int64_t(unique.size());
    return 0;
}
