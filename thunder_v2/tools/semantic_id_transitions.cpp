#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <omp.h>

extern "C" void train_code_transitions(
    int playlists, int codes, int max_distance, int threads, const int64_t *offsets, const int *items,
    const uint8_t *include, const int *catalog_codes, float *result
) {
    const int64_t matrix_size = int64_t(codes) * codes;
    std::vector<std::vector<float>> counts(threads);
    #pragma omp parallel num_threads(threads)
    {
        int lane = omp_get_thread_num();
        auto &state = counts[lane];
        state.resize(matrix_size);
        #pragma omp for schedule(dynamic, 128)
        for (int list = 0; list < playlists; ++list) {
            if (!include[list]) continue;
            int64_t end = offsets[list + 1];
            for (int64_t source = offsets[list]; source < end - 1; ++source) {
                int code = catalog_codes[items[source]];
                if (code < 0) continue;
                const int64_t row = int64_t(code) * codes;
                auto limit = std::min(end, source + max_distance + 1);
                for (int64_t target = source + 1; target < limit; ++target) {
                    int other = catalog_codes[items[target]];
                    if (other >= 0) state[row + other] += 1.f / (1.f + .13f * float(target - source - 1));
                }
            }
        }
    }
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t i = 0; i < matrix_size; ++i) {
        float sum = 0;
        for (const auto &lane : counts) if (!lane.empty()) sum += lane[i];
        result[i] = sum;
    }
}
