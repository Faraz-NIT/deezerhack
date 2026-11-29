#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace {
constexpr int cutoff = 50;
constexpr std::array<int, 4> sample_sizes{5, 5, 4, 2};

double harmonic(double ndcg, double recall) {
    return ndcg + recall > 0 ? 2 * ndcg * recall / (ndcg + recall) : 0;
}

std::uint32_t random_step(std::uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

struct Sample {
    std::array<int, 5> ranks{};
    int count = 0;

    void include(int rank, int capacity, std::uint32_t &random) {
        if (++count <= capacity) {
            ranks[count - 1] = rank;
        } else {
            const int slot = random_step(random) % count;
            if (slot < capacity) ranks[slot] = rank;
        }
    }
};
}

extern "C" void rank_swap_gradients(
    const float *scores, const std::uint8_t *labels, const std::int64_t *offsets,
    const std::int32_t *hidden, const double *query_weights, int queries, int threads,
    std::uint32_t seed, bool harmonic_gain, std::int32_t *order, double *contributions,
    float *gradient, float *hessian, double *summary
) {
    std::array<double, cutoff> discount{};
    std::array<double, cutoff + 1> ideal{};
    for (int rank = 0; rank < cutoff; ++rank) {
        discount[rank] = 1 / std::log2(rank + 2.0);
        ideal[rank + 1] = ideal[rank] + discount[rank];
    }
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int query = 0; query < queries; ++query) {
        const auto start = offsets[query];
        const auto end = offsets[query + 1];
        const int count = end - start;
        auto *indices = order + start;
        std::iota(indices, indices + count, 0);
        std::sort(indices, indices + count, [&](int first, int second) {
            const float a = scores[start + first];
            const float b = scores[start + second];
            return (a > b) || (a == b && first < second);
        });
        int hits = 0;
        double dcg = 0;
        for (int rank = 0; rank < std::min(count, cutoff); ++rank) {
            if (labels[start + indices[rank]]) {
                dcg += discount[rank];
                ++hits;
            }
        }
        const double weight = query_weights[query];
        contributions[2 * query] = weight * dcg / ideal[std::min(hidden[query], cutoff)];
        contributions[2 * query + 1] = weight * hits / hidden[query];
        std::fill(gradient + start, gradient + end, 0);
        std::fill(hessian + start, hessian + end, 0);
    }

    double ndcg = 0;
    double recall = 0;
    for (int query = 0; query < queries; ++query) {
        ndcg += contributions[2 * query];
        recall += contributions[2 * query + 1];
    }
    const double score = harmonic(ndcg, recall);
    summary[0] = ndcg;
    summary[1] = recall;
    summary[2] = score;

    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int query = 0; query < queries; ++query) {
        const auto start = offsets[query];
        const int count = offsets[query + 1] - start;
        const auto *indices = order + start;
        const double weight = query_weights[query];
        const double ndcg_scale = weight / ideal[std::min(hidden[query], cutoff)];
        const double recall_scale = weight / hidden[query];
        std::uint32_t random = (0x9e3779b9u * (query + 1)) ^ (seed * 0x85ebca6bu);
        if (!random) random = 1;
        std::array<std::array<Sample, 4>, 2> classes{};
        for (int rank = 0; rank < count; ++rank) {
            const int region = (rank >= 25) + (rank >= cutoff) + (rank >= 100);
            classes[labels[start + indices[rank]]][region].include(rank, sample_sizes[region], random);
        }
        for (int a = 0; a < 4; ++a) {
            const auto &positives = classes[1][a];
            for (int b = 0; b < 4; ++b) {
                if (a >= 2 && b >= 2) continue;
                const auto &negatives = classes[0][b];
                for (int i = 0; i < std::min(positives.count, sample_sizes[a]); ++i) {
                    const int rp = positives.ranks[i];
                    const auto p = start + indices[rp];
                    const double dp = rp < cutoff ? discount[rp] : 0;
                    for (int j = 0; j < std::min(negatives.count, sample_sizes[b]); ++j) {
                        const int rn = negatives.ranks[j];
                        const auto n = start + indices[rn];
                        const double dn = rn < cutoff ? discount[rn] : 0;
                        const double delta_ndcg = ndcg_scale * (dn - dp);
                        const double delta_recall = recall_scale * ((rn < cutoff) - (rp < cutoff));
                        const double swap = harmonic_gain
                            ? harmonic(ndcg + delta_ndcg, recall + delta_recall) - score
                            : delta_ndcg;
                        const double magnitude = std::abs(swap) * queries;
                        const double diff = std::clamp(double(scores[p]) - scores[n], -40., 40.);
                        const double probability = 1 / (1 + std::exp(diff));
                        const float lambda = magnitude * probability;
                        const float curvature = lambda * (1 - probability);
                        gradient[p] -= lambda;
                        gradient[n] += lambda;
                        hessian[p] += curvature;
                        hessian[n] += curvature;
                    }
                }
            }
        }
    }
}
