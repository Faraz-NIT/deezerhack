#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
constexpr int FEATURES = 11;

struct Memberships {
    std::vector<int> track_ptr;
    std::vector<int> postings;
    std::vector<int> sizes;
    int tracks_seen = 0;
    int used_playlists = 0;

    Memberships(int track_count, int playlist_count, const int64_t *ptr, const int *tracks, const uint8_t *keep)
        : track_ptr(track_count + 1), sizes(playlist_count) {
        std::vector<int> row_ptr(playlist_count + 1);
        std::vector<int> unique_records;
        std::vector<int> row;
        unique_records.reserve(ptr[playlist_count]);
        for (int p = 0; p < playlist_count; ++p) {
            if (keep[p]) {
                row.assign(tracks + ptr[p], tracks + ptr[p + 1]);
                std::sort(row.begin(), row.end());
                row.erase(std::unique(row.begin(), row.end()), row.end());
                sizes[p] = int(row.size());
                if (!row.empty()) ++used_playlists;
                unique_records.insert(unique_records.end(), row.begin(), row.end());
                for (int track : row) ++track_ptr[track + 1];
            }
            row_ptr[p + 1] = int(unique_records.size());
        }
        for (int tr = 0; tr < track_count; ++tr) {
            if (track_ptr[tr + 1]) ++tracks_seen;
            track_ptr[tr + 1] += track_ptr[tr];
        }
        postings.resize(unique_records.size());
        std::vector<int> next = track_ptr;
        for (int p = 0; p < playlist_count; ++p) {
            for (int offset = row_ptr[p]; offset < row_ptr[p + 1]; ++offset) {
                postings[next[unique_records[offset]]++] = p;
            }
        }
    }
};
}

extern "C" int bayesian_playlist_sets(
    int tracks_count, int playlists_count, int queries, int width, int threads, double concentration,
    const int64_t *play_ptr, const int *train_tracks, const uint8_t *keep,
    const int64_t *seed_ptr, const int *seed_tracks, const int *candidates,
    float *result, double *query_constants, int64_t *statistics
) {
    const Memberships index(tracks_count, playlists_count, play_ptr, train_tracks, keep);
    if (index.tracks_seen <= 0) return -1;
    std::vector<int> counts_by_query(queries), sizes;
    for (int q = 0; q < queries; ++q) {
        counts_by_query[q] = int(seed_ptr[q + 1] - seed_ptr[q]);
        sizes.push_back(counts_by_query[q]);
    }
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    const int arities = int(sizes.size());
    std::vector<int> size_index(sizes.back() + 1, -1);
    for (int i = 0; i < arities; ++i) size_index[sizes[i]] = i;
    std::vector<double> alpha(playlists_count), beta(playlists_count), zero_constant(arities);
    std::vector<float> idf(playlists_count);
    std::vector<float> absent(int64_t(playlists_count) * arities);
    for (int p = 0; p < playlists_count; ++p) {
        if (!index.sizes[p]) continue;
        double mean = (index.sizes[p] + .5) / (index.tracks_seen + 1.);
        alpha[p] = concentration * mean;
        beta[p] = concentration * (1 - mean);
        idf[p] = float(std::log((index.tracks_seen + 1.) / (index.sizes[p] + 1.)));
        for (int i = 0; i < arities; ++i) {
            const double omission = std::log1p(sizes[i] / beta[p]);
            absent[int64_t(p) * arities + i] = float(-omission);
            zero_constant[i] += omission - std::log1p(sizes[i] / concentration);
        }
    }

    std::vector<int> unique;
    std::vector<int> track_index(tracks_count, -1);
    for (int64_t j = 0; j < int64_t(queries) * width; ++j) {
        int tr = candidates[j];
        if (tr >= 0 && track_index[tr] < 0) {
            track_index[tr] = int(unique.size());
            unique.push_back(tr);
        }
    }
    std::vector<double> costs(int64_t(unique.size()) * arities);
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 64)
    for (int i = 0; i < int(unique.size()); ++i) {
        int track = unique[i];
        auto *score = costs.data() + int64_t(i) * arities;
        for (int j = index.track_ptr[track]; j < index.track_ptr[track + 1]; ++j) {
            auto *terms = absent.data() + int64_t(index.postings[j]) * arities;
            for (int k = 0; k < arities; ++k) score[k] += terms[k];
        }
    }
    absent.clear();
    absent.shrink_to_fit();
    std::fprintf(stderr, "Built %zu binary memberships, %d active playlists, %zu requested tracks and %d seed counts\n",
                 index.postings.size(), index.used_playlists, unique.size(), arities);

    #pragma omp parallel num_threads(threads)
    {
        std::vector<uint8_t> overlaps(playlists_count);
        std::vector<float> positive(playlists_count);
        std::vector<int> touched;
        #pragma omp for schedule(dynamic, 12)
        for (int q = 0; q < queries; ++q) {
            const int size = counts_by_query[q];
            const int size_idx = size_index[size];
            for (int p = seed_ptr[q]; p < seed_ptr[q + 1]; ++p) {
                int seed = seed_tracks[p];
                for (int j = index.track_ptr[seed]; j < index.track_ptr[seed + 1]; ++j) {
                    int group = index.postings[j];
                    if (overlaps[group] == 0) touched.push_back(group);
                    ++overlaps[group];
                }
            }
            double common = zero_constant[size_idx];
            for (int group : touched) {
                const double hits = overlaps[group];
                const double leave = std::log1p(hits / (beta[group] + size - hits));
                positive[group] = float(std::log1p(hits / alpha[group]) + leave);
                common -= leave;
            }
            query_constants[q] = common;
            for (int c = 0; c < width; ++c) {
                const int64_t offset = int64_t(q) * width + c;
                int candidate = candidates[offset];
                if (candidate < 0) continue;
                int start = index.track_ptr[candidate], stop = index.track_ptr[candidate + 1];
                double correction = 0., weighted_any = 0., weighted_pairs = 0.;
                int common_lists = 0, pairs = 0, shared = 0, max_hits = 0;
                for (int j = start; j < stop; ++j) {
                    int group = index.postings[j], count = overlaps[group];
                    if (!count) continue;
                    ++common_lists;
                    pairs += count;
                    shared += (count >= 2);
                    max_hits = std::max(max_hits, count);
                    weighted_any += idf[group];
                    weighted_pairs += idf[group] * count;
                    correction += positive[group];
                }
                double penalty = costs[int64_t(track_index[candidate]) * arities + size_idx];
                auto *values = result + offset * FEATURES;
                values[0] = float(stop - start);
                values[1] = float(common_lists);
                values[2] = float(pairs);
                values[3] = float(shared);
                values[4] = float(weighted_any);
                values[5] = float(weighted_pairs);
                values[6] = float(max_hits);
                values[7] = float(correction + penalty);
                values[8] = float(correction);
                values[9] = float(penalty);
                values[10] = float(common + correction + penalty);
            }
            for (int p : touched) overlaps[p] = 0;
            touched.clear();
        }
    }
    statistics[0] = index.tracks_seen;
    statistics[1] = index.used_playlists;
    statistics[2] = int64_t(index.postings.size());
    statistics[3] = int64_t(unique.size());
    statistics[4] = arities;
    return 0;
}
