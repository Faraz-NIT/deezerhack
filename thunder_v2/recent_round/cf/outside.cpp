#include "triplets.cpp"
#include <unordered_map>
#include <unordered_set>

using Votes = std::array<float,2>;
using Bag = std::unordered_map<int,Votes>;

static void vote(const std::vector<int>& people,int quota,int side,int salt,double weight,
                 const int *ip,const int *ix,const std::unordered_set<int>& exclude,Bag &bag) {
    if (people.empty() || quota<1) return;
    quota=std::min(quota,int(people.size()));
    for (int i=0;i<quota;++i) {
        int at=(int)((i+0.5)*people.size()/quota);
        int p=people[(at+salt)%people.size()];
        int len=ip[p+1]-ip[p], step=std::max(1,(len+255)/256);
        const float w=float(weight/(quota*std::sqrt(double(std::max(1,len)))));
        for (int j=ip[p]+(p+salt)%step;j<ip[p+1];j+=step) {
            int song=ix[j];
            if(song<8249131 && !exclude.count(song)) bag[song][side]+=w;
        }
    }
}

extern "C" void retrieve(int nrow,int nseed,int depth,int width,int tracks,int donors,
        const int *sp,const int *sx,const int *ip,const int *ix,const int *seeds,
        const int *base,const int *rowids,int threads,int *result,float *weights) {
    #pragma omp parallel num_threads(threads)
    {
        std::vector<unsigned> marks(donors,0);
        std::vector<int> touched;
        #pragma omp for schedule(dynamic,4)
        for (int r=0;r<nrow;++r) {
            std::array<int,25> vis{}, degree{};
            int len=0, both[25][25]{};
            std::unordered_set<int> exclude(base+r*depth,base+(r+1)*depth);
            for (int j=0;j<nseed && len<25;++j) {
                int s=seeds[r*nseed+j];
                if(s<0 || s>=tracks || !exclude.insert(s).second || sp[s+1]-sp[s]<3) continue;
                vis[len]=s; degree[len]=sp[s+1]-sp[s]; ++len;
            }
            if(len<2) continue;
            for(int i=0;i<len;++i) {
                for(int k=sp[vis[i]];k<sp[vis[i]+1];++k) {
                    int p=sx[k]; unsigned mask=marks[p];
                    if(!mask) touched.push_back(p);
                    marks[p]|=1u<<i;
                    while(mask) {++both[__builtin_ctz(mask)][i]; mask&=mask-1;}
                }
            }
            std::vector<Pair> pairs;
            for(int i=0;i<len;++i) for(int j=i+1;j<len;++j) {
                int n=both[i][j];
                if(n>=3) pairs.push_back({i,j,n,n*std::sqrt(double(n)/(double(degree[i])*degree[j])),(1u<<i)|(1u<<j)});
            }
            std::stable_sort(pairs.begin(),pairs.end(),[](const Pair&a,const Pair&b){return a.priority>b.priority;});
            if(pairs.size()>3) pairs.resize(3);
            Bag votes;
            for(auto p:pairs) {
                std::vector<int> joint,only_a,only_b;
                int a=vis[p.i],b=vis[p.j];
                for(int k=sp[a];k<sp[a+1];++k) {
                    int d=sx[k];
                    if(marks[d] & (1u<<p.j)) joint.push_back(d);
                    else only_a.push_back(d);
                }
                for(int k=sp[b];k<sp[b+1];++k) if(!(marks[sx[k]] & (1u<<p.i))) only_b.push_back(sx[k]);
                // Force exactly equal donor budgets, and use a balanced mixture of the two marginals.
                int half=std::min({48,int(joint.size()/2),int(only_a.size()),int(only_b.size())});
                if(!half) continue;
                double w=std::sqrt(double(p.count));
                int salt=(rowids[r]*17+p.i*313+p.j*617)%1000003;
                vote(joint,2*half,0,salt,w,ip,ix,exclude,votes);
                vote(only_a,half,1,salt,w/2,ip,ix,exclude,votes);
                vote(only_b,half,1,salt,w/2,ip,ix,exclude,votes);
            }
            for(int side=0;side<2;++side) {
                std::vector<std::pair<float,int>> top;
                for(auto &v:votes) if(v.second[side]>0) top.emplace_back(-v.second[side],v.first);
                int n=std::min(width,int(top.size()));
                std::partial_sort(top.begin(),top.begin()+n,top.end());
                for(int k=0;k<n;++k) {
                    int pos=(r*2+side)*width+k, song=top[k].second;
                    result[pos]=song;
                    for(int a=0;a<2;++a) weights[2*pos+a]=votes[song][a];
                }
            }
            for(int p:touched) marks[p]=0;
            touched.clear();
        }
    }
}
