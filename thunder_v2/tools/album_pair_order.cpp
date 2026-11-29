#include <algorithm>
#include <cstdint>
#include <vector>

// Album indices and local track numbers are prevalidated by the Python caller.
extern "C" void count_album_order(
    int playlists, const int64_t* ptr, const int32_t* tracks, const uint8_t* keep,
    const int32_t* album, const int16_t* slot, const int32_t* size,
    const int64_t* offset, uint32_t* wins, uint32_t* random_wins) {
    struct Event { int32_t group; int16_t item; };
    std::vector<Event> events;
    std::vector<int> distinct;
    for (int p=0; p<playlists; ++p) {
        if (!keep[p]) continue;
        events.clear();
        for (auto i=ptr[p]; i<ptr[p+1]; ++i) {
            int t=tracks[i];
            if (album[t]>=0) events.push_back({album[t],slot[t]});
        }
        std::stable_sort(events.begin(),events.end(),[](Event a, Event b){return a.group<b.group;});
        for (size_t i=0; i<events.size();) {
            int group=events[i].group;
            distinct.clear();
            bool used[80]={false};
            while (i<events.size() && events[i].group==group) {
                int item=events[i++].item;
                if (!used[item]) { used[item]=true; distinct.push_back(item); }
            }
            uint32_t seed=static_cast<uint32_t>(p)*2654435761u+static_cast<uint32_t>(group)*2246822519u;
            seed^=seed>>16; seed*=2246822519u; seed^=seed>>13;
            for (size_t a=0; a<distinct.size(); ++a) {
                for (size_t b=a+1; b<distinct.size(); ++b) {
                    int u=distinct[a],v=distinct[b],n=size[group];
                    ++wins[offset[group]+u*n+v];
                    ++random_wins[offset[group]+((seed&1) ? u*n+v : v*n+u)];
                }
            }
        }
    }
}
