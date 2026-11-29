#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {
struct PlaylistIndex {
    std::vector<int> offsets;
    std::vector<int> groups;
    std::vector<int> posting_ptr;
    std::vector<int> posting_lists;
    int playlists = 0;

    PlaylistIndex(int playlist_count, int groups_count, const int64_t *track_ptr, const int *tracks,
                  const uint8_t *keep, const int *track_group)
        : offsets(playlist_count + 1), posting_ptr(groups_count + 1) {
        groups.reserve(track_ptr[playlist_count]);
        std::vector<int> seen;
        for (int list = 0; list < playlist_count; ++list) {
            if (keep[list]) {
                ++playlists;
                seen.clear();
                for (int64_t k = track_ptr[list]; k < track_ptr[list + 1]; ++k) {
                    int group = track_group[tracks[k]];
                    if (group >= 0) seen.push_back(group);
                }
                std::sort(seen.begin(), seen.end());
                seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
                for (int group : seen) {
                    groups.push_back(group);
                    ++posting_ptr[group + 1];
                }
            }
            offsets[list + 1] = int(groups.size());
        }
        for (int group = 0; group < groups_count; ++group) posting_ptr[group + 1] += posting_ptr[group];
        posting_lists.resize(groups.size());
        auto next = posting_ptr;
        for (int list = 0; list < playlist_count; ++list) {
            for (int p = offsets[list]; p < offsets[list + 1]; ++p) posting_lists[next[groups[p]]++] = list;
        }
    }
};

struct Exposure {
    int query;
    int seed_slot;
};
}

extern "C" int entity_pairs(
    int threads, int groups_count, int playlist_count, int queries, int width, int cap,
    const int64_t *tracks_ptr, const int *tracks, const uint8_t *keep, const int *track_group,
    const int64_t *seed_ptr, const int *seeds, const int *candidate_groups,
    int *degree, int *sample_size, uint16_t *observed
) {
    const PlaylistIndex index(playlist_count, groups_count, tracks_ptr, tracks, keep, track_group);
    for (int g = 0; g < groups_count; ++g) degree[g] = index.posting_ptr[g + 1] - index.posting_ptr[g];
    std::unordered_map<int, std::vector<Exposure>> wanted;
    for (int row = 0; row < queries; ++row) {
        for (int p = seed_ptr[row]; p < seed_ptr[row + 1]; ++p) wanted[seeds[p]].push_back({row, p});
    }
    std::vector<int> active;
    active.reserve(wanted.size());
    for (const auto &[group, exposures] : wanted) active.push_back(group);
    const auto &query_groups = wanted;
    #pragma omp parallel for num_threads(threads) schedule(dynamic, 12)
    for (int k = 0; k < int(active.size()); ++k) {
        int source = active[k];
        int total = degree[source];
        int take = std::min(total, cap);
        if (!take) continue;
        const auto &exposures = query_groups.at(source);
        std::unordered_map<int, int> counts;
        counts.reserve(std::min<int64_t>(int64_t(exposures.size()) * width, groups_count));
        for (auto [row, slot] : exposures) {
            auto *targets = candidate_groups + int64_t(row) * width;
            for (int j = 0; j < width; ++j) {
                int target = targets[j];
                if (target >= 0 && target != source) counts.try_emplace(target, 0);
            }
        }
        if (counts.empty()) continue;
        for (int i = 0; i < take; ++i) {
            int offset = (int64_t(2 * i + 1) * total) / (2 * take);
            int list = index.posting_lists[index.posting_ptr[source] + offset];
            for (int j = index.offsets[list]; j < index.offsets[list + 1]; ++j) {
                auto target = counts.find(index.groups[j]);
                if (target != counts.end()) ++target->second;
            }
        }
        for (auto [row, slot] : exposures) {
            sample_size[slot] = take;
            auto *targets = candidate_groups + int64_t(row) * width;
            auto *hits = observed + int64_t(slot) * width;
            for (int j = 0; j < width; ++j) {
                auto found = counts.find(targets[j]);
                if (found != counts.end()) hits[j] = uint16_t(found->second);
            }
        }
    }
    return index.playlists;
}
