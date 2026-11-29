#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace {
using I32=std::int32_t;
using U64=std::uint64_t;

int common(const I32* a,const I32* end,const I32* b,const I32* last) {
    if (end-a>last-b) {
        std::swap(a,b);
        std::swap(end,last);
    }
    int count=0;
    if ((last-b)>8*(end-a)) {
        while (a<end && b<last) {
            b=std::lower_bound(b,last,*a);
            if (b<last && *b==*a) {++count; ++b;}
            ++a;
        }
    } else {
        while (a<end && b<last) {
            if (*a<*b) ++a;
            else if (*b<*a) ++b;
            else {++count; ++a; ++b;}
        }
    }
    return count;
}
}

extern "C" void slim_support(int vocab,int targets,int width,int threads,
    const I32* row_ptr,const I32* row_track,const I32* item_ptr,const I32* item_donor,const float* sqrt_degree,
    I32* support,float* marginal) {
    #pragma omp parallel num_threads(threads)
    {
        std::vector<int> counts(vocab);
        std::vector<int> observed;
        std::vector<std::pair<float,I32>> candidates;
        #pragma omp for schedule(dynamic,16)
        for (int t=0;t<targets;++t) {
            observed.clear();
            candidates.clear();
            for (int k=item_ptr[t];k<item_ptr[t+1];++k) {
                const int donor=item_donor[k];
                for (int at=row_ptr[donor];at<row_ptr[donor+1];++at) {
                    const int p=row_track[at];
                    if (p==t) continue;
                    if (!counts[p]++) observed.push_back(p);
                }
            }
            candidates.reserve(observed.size());
            for (const int p:observed) {
                candidates.emplace_back(counts[p]/(sqrt_degree[t]*sqrt_degree[p]),p);
                counts[p]=0;
            }
            const int limit=std::min(width,int(candidates.size()));
            std::partial_sort(candidates.begin(),candidates.begin()+limit,candidates.end(),[](const auto& a,const auto& b){
                return a.first!=b.first ? a.first>b.first : a.second<b.second;
            });
            for (int i=0;i<limit;++i) {
                support[t*width+i]=candidates[i].second;
                marginal[t*width+i]=candidates[i].first;
            }
        }
    }
}

extern "C" void slim_intersections(int pairs,int threads,const U64* keys,const I32* item_ptr,const I32* donors,I32* result) {
    #pragma omp parallel for num_threads(threads) schedule(dynamic,256)
    for (int i=0;i<pairs;++i) {
        const int a=int(keys[i]>>32), b=int(keys[i]&0xffffffffULL);
        result[i]=common(donors+item_ptr[a],donors+item_ptr[a+1],donors+item_ptr[b],donors+item_ptr[b+1]);
    }
}

extern "C" void slim_elastic(int targets,int width,int iterations,int threads,float l1,float l2,
    const float* gram,const float* marginal,float* fitted,float* independent,float* diagnostics) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int t=0;t<targets;++t) {
        const float* G=gram+std::int64_t(t)*width*width;
        const float* C=marginal+t*width;
        float* W=fitted+t*width;
        float* V=independent+t*width;
        for (int j=0;j<width;++j) W[j]=V[j]=std::max(0.f,(C[j]-l1)/(1.f+l2));
        for (int sweep=0;sweep<iterations;++sweep) {
            float size=0.f;
            for (int j=0;j<width;++j) {
                float corr=0.f;
                for (int k=0;k<width;++k) if (k!=j) corr+=G[j*width+k]*W[k];
                const float fresh=std::max(0.f,(C[j]-corr-l1)/(1.f+l2));
                size=std::max(size,std::abs(fresh-W[j]));
                W[j]=fresh;
            }
            if (size<1e-7f) break;
        }
        auto objective=[&](const float* m) {
            float loss=.5f;
            for (int j=0;j<width;++j) {
                float gm=0.f;
                for (int k=0;k<width;++k) gm+=G[j*width+k]*m[k];
                loss+=m[j]*(.5f*gm-C[j]+l1+.5f*l2*m[j]);
            }
            return loss;
        };
        float violation=0.f;
        for (int j=0;j<width;++j) {
            float gradient=l1-C[j]+l2*W[j];
            for (int k=0;k<width;++k) gradient+=G[j*width+k]*W[k];
            violation=std::max(violation,W[j]>0.f ? std::abs(gradient) : std::max(-gradient,0.f));
        }
        diagnostics[t*3]=objective(W);
        diagnostics[t*3+1]=objective(V);
        diagnostics[t*3+2]=violation;
    }
}
