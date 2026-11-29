#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

// Expected 111 cell under no three-way log-linear interaction.
// All three two-song margins are fixed. Half a donor per cell keeps finite odds.
static double expected(double total, double a, double b, double c,
                       double ab, double ac, double bc) {
    total += 4; a += 2; b += 2; c += 2; ab += 1; ac += 1; bc += 1;
    double lo = std::max({0., ab+ac-a, ab+bc-b, ac+bc-c});
    double hi = std::min({ab, ac, bc, total-a-b-c+ab+ac+bc});
    for (int iter=0; iter<18; ++iter) {
        const double x = (lo+hi)/2;
        const double lhs = x*(a-ab-ac+x)*(b-ab-bc+x)*(c-ac-bc+x);
        const double rhs = (ab-x)*(ac-x)*(bc-x)*(total-a-b-c+ab+ac+bc-x);
        if (lhs > rhs) hi=x; else lo=x;
    }
    return (lo+hi)/2;
}

struct Pair { int i, j, count; double priority; unsigned mask; };

extern "C" void score(int nrow, int nseed, int depth, int tracks, int donors,
                      const int *ptr, const int *posting, const int *seeds,
                      const int *heads, int threads, float *actual, float *nullscore,
                      int *matched) {
    #pragma omp parallel num_threads(threads)
    {
        std::vector<unsigned> marks(donors, 0);
        std::vector<int> touched;
        #pragma omp for schedule(dynamic, 8)
        for (int r=0; r<nrow; ++r) {
            std::array<int,25> visible{}, degrees{};
            int length=0;
            for (int j=0; j<nseed && length<25; ++j) {
                int s=seeds[r*nseed+j];
                if (s<0 || s>=tracks || ptr[s+1]-ptr[s]<3) continue;
                if (std::find(visible.begin(),visible.begin()+length,s) != visible.begin()+length) continue;
                degrees[length]=ptr[s+1]-ptr[s];
                visible[length++]=s;
            }
            if (length<2) continue;
            int both[25][25]{};
            for (int i=0; i<length; ++i) {
                int seed=visible[i];
                for (int k=ptr[seed]; k<ptr[seed+1]; ++k) {
                    int row=posting[k];
                    unsigned mask=marks[row];
                    if (!mask) touched.push_back(row);
                    marks[row] |= 1u << i;
                    while (mask) {
                        int j=__builtin_ctz(mask);
                        ++both[j][i];
                        mask &= mask-1;
                    }
                }
            }
            std::vector<Pair> pairs;
            for (int i=0; i<length; ++i) for (int j=i+1; j<length; ++j) {
                const int n=both[i][j];
                if (n<3) continue;
                const double p=n*std::sqrt(double(n)/(double(degrees[i])*degrees[j]));
                pairs.push_back({i,j,n,p,(1u<<i)|(1u<<j)});
            }
            std::stable_sort(pairs.begin(),pairs.end(),[](const Pair &a,const Pair &b){
                return a.priority>b.priority;
            });
            if (pairs.size()>6) pairs.resize(6);
            matched[r]=pairs.size();
            unsigned relevant=0;
            for (auto &p:pairs) relevant |= p.mask;
            for (int col=0; !pairs.empty() && col<depth; ++col) {
                int song=heads[r*depth+col];
                if (song<0 || song>=tracks) continue;
                int single[25]{}, triple[6]{};
                for (int k=ptr[song]; k<ptr[song+1]; ++k) {
                    unsigned mask=marks[posting[k]] & relevant;
                    if (!mask) continue;
                    if (mask & (mask-1)) for (unsigned j=0;j<pairs.size();++j)
                        triple[j] += ((mask & pairs[j].mask)==pairs[j].mask);
                    while (mask) { ++single[__builtin_ctz(mask)]; mask &= mask-1; }
                }
                double a=0, e=0, w=0;
                for (unsigned j=0;j<pairs.size();++j) {
                    auto p=pairs[j];
                    double null=expected(donors,degrees[p.i],degrees[p.j],ptr[song+1]-ptr[song],
                                         p.count,single[p.i],single[p.j]);
                    double weight=std::sqrt(double(p.count));
                    w+=weight;
                    a+=weight*std::log((triple[j]+2.5)/(p.count+5.));
                    e+=weight*std::log((null+2.)/(p.count+5.));
                }
                actual[r*depth+col]=a/w;
                nullscore[r*depth+col]=e/w;
            }
            for (int row:touched) marks[row]=0;
            touched.clear();
        }
    }
}
