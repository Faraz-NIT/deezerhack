// Exact k=2 normalized co-occurrence neighbours for requested rows of a binary graph.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct Pair {
    int id[2] = {-1,-1};
    double value[2] = {0.,0.};
    void add(int candidate, double score) {
        if (!(score > 0.)) return;
        for (int k=0; k<2; ++k) {
            if (score > value[k] || (score == value[k] && candidate < id[k])) {
                if (k == 0) { id[1]=id[0]; value[1]=value[0]; }
                id[k]=candidate; value[k]=score;
                return;
            }
        }
    }
};

// For items the graph already includes the query node. For new playlists fold in the
// visible binary incidence as a single extra row. Sentinel ntarget denotes that query.
extern "C" void neighbors(int nquery, int ntarget, int threads, int fold,
        const int* query_ids, const int* qptr, const int* qidx,
        const int* ptr, const int* idx, const double* degrees,
        const int* seed_degree, int* out, float* weights) {
    #pragma omp parallel num_threads(threads)
    {
        std::vector<int> count(ntarget,0), touched;
        #pragma omp for schedule(dynamic, 8)
        for (int i=0;i<nquery;++i) {
            int q=query_ids[i];
            double d_self=0.;
            touched.clear();
            for(int a=qptr[q];a<qptr[q+1];++a) {
                int h=qidx[a];
                if(fold) d_self+=1.+seed_degree[h];
                for(int j=ptr[h];j<ptr[h+1];++j) {
                    int item=idx[j];
                    if(!count[item]++) touched.push_back(item);
                }
            }
            Pair p;
            // The left-hand D^(-1/2) cancels in the row ranking and max-weight ratio.
            if(fold && d_self>0) p.add(ntarget,(qptr[q+1]-qptr[q])/std::sqrt(d_self));
            for(int target:touched) {
                int common=count[target]; count[target]=0;
                double d=degrees[target]+(fold?common:0.);
                if(d>0) p.add(target,common/std::sqrt(d));
            }
            if(p.id[0]<0) {p.id[0]=fold?ntarget:q; p.value[0]=1.;}
            out[i*2]=p.id[0];
            out[i*2+1]=p.id[1]<0?p.id[0]:p.id[1];
            weights[i*2]=1.f;
            weights[i*2+1]=float(p.value[1]/p.value[0]);
        }
    }
}
