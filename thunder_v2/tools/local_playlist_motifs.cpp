#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {
using I64 = std::int64_t;
using I32 = std::int32_t;
using U8 = std::uint8_t;
constexpr int Arms = 3;
constexpr int QueryWidth = 10;
constexpr int Gap = 6;
constexpr int Follow = 12;
using Evidence = std::array<float, Arms>;

int seed_token(I32 song, const std::array<I32, QueryWidth>& query, int length) {
    for (int i = 0; i < length; ++i) if (query[i] == song) return i;
    return -1;
}

bool valid_pair(int a, int b, bool ordered) {
    const int gap = b - a;
    return ordered ? (gap > 0 && gap <= 4) : (gap != 0 && std::abs(gap) <= 4);
}

Evidence endpoint(const std::vector<int>& match, int last, const U8* permuted) {
    Evidence result{};
    const int c = match[last];
    for (int j = std::max(0,last-Gap); j < last; ++j) {
        const int b = match[j];
        if (b < 0 || b == c) continue;
        const std::array<int, Arms> r2{b,permuted[b],b};
        const std::array<int, Arms> r3{c,permuted[c],c};
        const float pair = 1.f/(1.f+.125f*(last-j-1));
        for (int arm = 0; arm < Arms; ++arm) {
            if (!valid_pair(r2[arm],r3[arm],arm != 2)) continue;
            result[arm] = std::max(result[arm],pair);
            for (int k = std::max(0,j-Gap); k < j; ++k) {
                const int a = match[k];
                if (a < 0 || a == b || a == c) continue;
                const int r1 = arm == 1 ? permuted[a] : a;
                if (valid_pair(r1,r2[arm],arm != 2)) {
                    const float triple = 1.65f*pair/(1.f+.125f*(j-k-1));
                    result[arm] = std::max(result[arm],triple);
                }
            }
        }
    }
    return result;
}
}

extern "C" void local_playlist_motifs(
    int queries, int donors_per_query, int head_width, int top_width, int targets, int threads,
    const I64* train_ptr, const I32* tracks, const I32* canonical,
    const I64* seed_ptr, const I32* seeds, const U8* scenario, const U8* shuffle,
    const I32* donors, const float* similarity, const I32* head, float* features,
    I32* proposals, float* proposal_scores, I32* diagnostics) {
    #pragma omp parallel for num_threads(threads) schedule(dynamic,32)
    for (int q = 0; q < queries; ++q) {
        const int n = int(seed_ptr[q+1]-seed_ptr[q]);
        if (scenario[q]<2 || scenario[q]>4 || n<2 || n>QueryWidth) continue;
        const auto* permuted = shuffle+I64(q)*QueryWidth;
        std::array<I32,QueryWidth> query{};
        for (int i=0;i<n;++i) query[i]=canonical[seeds[seed_ptr[q]+i]];
        const auto* neighbors=donors+I64(q)*donors_per_query;
        const auto* scores=similarity+I64(q)*donors_per_query;
        std::unordered_map<I32,Evidence> votes;
        float mass = 0.f;
        for (int d=0;d<donors_per_query;++d) {
            const int donor=neighbors[d];
            const I64 start=train_ptr[donor];
            const int count=int(train_ptr[donor+1]-start);
            if (count<3) continue;
            const float weight=std::exp((scores[d]-scores[0])/.06f)/std::sqrt(float(1+count));
            mass+=weight;
            std::vector<int> match(count);
            unsigned early=0;
            for (int i=0;i<count;++i) {
                match[i]=seed_token(canonical[tracks[start+i]],query,n);
                if (i<n+7 && match[i]>=0) early|=(1u<<match[i]);
            }
            const bool below_near_gate=(__builtin_popcount(early)*2<=n);
            std::array<bool,Arms> active{};
            std::unordered_map<I32,Evidence> strongest;
            for (int finish=1;finish+1<count;++finish) {
                if (match[finish]<0) continue;
                const auto local=endpoint(match,finish,permuted);
                if (*std::max_element(local.begin(),local.end())<=0.f) continue;
                for (int next=finish+1;next<std::min(count,finish+1+Follow);++next) {
                    const I32 track=tracks[start+next];
                    if (track>=targets || match[next]>=0) continue;
                    const float decay=4.f/(3.f+next-finish);
                    auto& bound=strongest[track];
                    for (int arm=0;arm<Arms;++arm) {
                        bound[arm]=std::max(bound[arm],local[arm]*decay);
                        active[arm]=active[arm] || local[arm]>0.f;
                    }
                }
            }
            for (int arm=0;arm<Arms;++arm) diagnostics[I64(q)*4+arm]+=int(active[arm]);
            diagnostics[I64(q)*4+3]+=int(active[0] && below_near_gate);
            for (const auto& [track,value]:strongest) {
                auto& total=votes[track];
                for (int arm=0;arm<Arms;++arm) total[arm]+=weight*value[arm];
            }
        }
        if (!(mass>0.f)) continue;
        for (int j=0;j<head_width;++j) {
            const I32 track=head[I64(q)*head_width+j];
            if (track<0) continue;
            auto at=votes.find(track);
            if (at==votes.end()) continue;
            for (int arm=0;arm<Arms;++arm) features[(I64(arm)*queries+q)*head_width+j]=at->second[arm]/mass;
        }
        for (int arm=0;arm<Arms;++arm) {
            std::vector<std::pair<float,I32>> best;
            for (const auto& [track,value]:votes) if (value[arm]>0.f) best.emplace_back(value[arm],track);
            const int width=std::min(top_width,int(best.size()));
            std::partial_sort(best.begin(),best.begin()+width,best.end(),[](const auto& a,const auto& b){
                return a.first!=b.first ? a.first>b.first : a.second<b.second;
            });
            for (int j=0;j<width;++j) {
                const I64 slot=(I64(arm)*queries+q)*top_width+j;
                proposals[slot]=best[j].second;
                proposal_scores[slot]=best[j].first/mass;
            }
        }
    }
}
