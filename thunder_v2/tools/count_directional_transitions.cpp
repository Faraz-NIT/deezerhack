// Count only requested directed song pairs, using matched playlist shuffles.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace {
using U64 = std::uint64_t;
using I64 = std::int64_t;
using I32 = std::int32_t;
constexpr U64 kEmpty = std::numeric_limits<U64>::max();
constexpr int kColumns = 6;
constexpr int kRadius = 4;

U64 hash(U64 key) {
    key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
    key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
    return key ^ (key >> 31);
}

U64 pair_key(I32 left, I32 right) {
    return (U64(std::uint32_t(left)) << 32) | std::uint32_t(right);
}

class ShuffleRng {
public:
    using result_type = U64;
    explicit ShuffleRng(U64 seed) : state_(seed) {}
    static constexpr U64 min() { return 0; }
    static constexpr U64 max() { return std::numeric_limits<U64>::max(); }
    U64 operator()() {
        state_ += 0x9e3779b97f4a7c15ULL;
        return hash(state_);
    }
private:
    U64 state_;
};

class PairLookup {
public:
    PairLookup(const U64* keys, I32 count) {
        std::size_t capacity = 1;
        while (capacity < std::size_t(count) * 2) capacity *= 2;
        mask_ = capacity - 1;
        keys_.assign(capacity, kEmpty);
        indexes_.resize(capacity);
        for (I32 i = 0; i < count; ++i) {
            const U64 key = keys[i];
            std::size_t slot = hash(key) & mask_;
            while (keys_[slot] != kEmpty) slot = (slot + 1) & mask_;
            keys_[slot] = key;
            indexes_[slot] = i;
        }
    }

    I32 index(I32 left, I32 right) const {
        const U64 key = pair_key(left, right);
        std::size_t slot = hash(key) & mask_;
        while (keys_[slot] != kEmpty) {
            if (keys_[slot] == key) return indexes_[slot];
            slot = (slot + 1) & mask_;
        }
        return -1;
    }

private:
    std::size_t mask_ = 0;
    std::vector<U64> keys_;
    std::vector<I32> indexes_;
};

void count_order(const std::vector<int>& order, const std::vector<I32>& songs,
                 const std::uint8_t* anchors, const PairLookup& dictionary, int column, I32* counter) {
    const int length = static_cast<int>(order.size());
    for (int i = 0; i < length; ++i) {
        const I32 left = songs[order[i]];
        for (int j = i + 1; j < std::min(length, i + kRadius + 1); ++j) {
            const I32 right = songs[order[j]];
            if (left == right) continue;
            const int weight = 1 << (kRadius - (j - i));
            if (anchors[left]) {
                const I32 target = dictionary.index(left, right);
                if (target >= 0) counter[I64(target) * kColumns + column] += weight;
            }
            if (anchors[right]) {
                const I32 target = dictionary.index(right, left);
                if (target >= 0) counter[I64(target) * kColumns + column + 1] += weight;
            }
        }
    }
}
}  // namespace

extern "C" void count_directional_transitions(
    int threads, int playlists, I32 pair_count, const I64* offsets, const I32* tracks,
    const I32* track_song, const I32* track_album, const std::uint8_t* include,
    const std::uint8_t* anchors, const U64* requested, I32* scratch, I32* output) {
    if (pair_count <= 0) return;
    const PairLookup dictionary(requested, pair_count);
    const I64 stride = I64(pair_count) * kColumns;
    // Divide rows into stable shards so the same control shuffles run at any concurrency.
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int shard = 0; shard < threads; ++shard) {
        std::vector<I32> canonical;
        std::vector<int> order, block_order;
        std::vector<std::pair<int, int>> runs;
        I32* counts = scratch + I64(shard) * stride;
        for (int playlist = shard; playlist < playlists; playlist += threads) {
            if (!include[playlist]) continue;
            const I32* members = tracks + offsets[playlist];
            const int length = static_cast<int>(offsets[playlist + 1] - offsets[playlist]);
            if (length < 2) continue;
            canonical.resize(length);
            bool wanted = false;
            for (int slot = 0; slot < length; ++slot) {
                canonical[slot] = track_song[members[slot]];
                wanted = wanted || anchors[canonical[slot]];
            }
            if (!wanted) continue;
            order.resize(length);
            std::iota(order.begin(), order.end(), 0);
            count_order(order, canonical, anchors, dictionary, 0, counts);

            ShuffleRng rng(hash(U64(playlist) ^ 0x74aa8ad1ac1448fdULL));
            std::shuffle(order.begin(), order.end(), rng);
            count_order(order, canonical, anchors, dictionary, 2, counts);

            runs.clear();
            for (int start = 0; start < length;) {
                const I32 album = track_album[members[start]];
                int end = start + 1;
                while (album >= 0 && end < length && track_album[members[end]] == album) ++end;
                runs.emplace_back(start, end);
                start = end;
            }
            block_order.resize(runs.size());
            std::iota(block_order.begin(), block_order.end(), 0);
            std::shuffle(block_order.begin(), block_order.end(), rng);
            int next = 0;
            for (int block : block_order) {
                for (int slot = runs[block].first; slot < runs[block].second; ++slot) order[next++] = slot;
            }
            count_order(order, canonical, anchors, dictionary, 4, counts);
        }
    }
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (I64 i = 0; i < stride; ++i) {
        I32 sum = 0;
        for (int shard = 0; shard < threads; ++shard) sum += scratch[I64(shard) * stride + i];
        output[i] = sum;
    }
}
