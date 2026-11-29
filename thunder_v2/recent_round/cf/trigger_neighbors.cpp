#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

// Donor playlists are sampled deterministically from the complete allowlist.
extern "C" void build(int n,int width,const int* queries,const int* sp,const int* sx,
                     const int* ip,const int* ix,int threads,int* ids) {
    #pragma omp parallel for schedule(dynamic,8) num_threads(threads)
    for (int r=0;r<n;++r) {
        int q=queries[r], freq=sp[q+1]-sp[q], quota=std::min(freq,96);
        std::unordered_map<int,double> weights;
        for(int j=0;j<quota;++j) {
            int pos=((int)((j+0.5)*freq/quota)+(unsigned(q)*65537u)%unsigned(freq))%freq;
            int p=sx[sp[q]+pos], len=ip[p+1]-ip[p], stride=std::max(1,(len+255)/256);
            for(int k=ip[p]+(p%stride);k<ip[p+1];k+=stride) {
                int s=ix[k];
                if(s!=q && s<8249131) weights[s]+=1./std::sqrt(double(len));
            }
        }
        std::vector<std::pair<double,int>> top;
        for(auto v:weights) top.emplace_back(-v.second/std::pow(5.+sp[v.first+1]-sp[v.first],0.18),v.first);
        int take=std::min(width,int(top.size()));
        std::partial_sort(top.begin(),top.begin()+take,top.end());
        for(int j=0;j<take;++j) ids[r*width+j]=top[j].second;
    }
}
