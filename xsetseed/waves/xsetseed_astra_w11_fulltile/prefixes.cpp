// Exact modular prefix joins and independent signed zero-offset direct pair checks.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

struct Label { int q,x,y,a,b; long long noise; };
using U=uint64_t;
int main() {
    int k,c,nr; long long W;
    if (!(std::cin>>k>>c>>W>>nr)) return 2;
    std::vector<int> depths(nr); for(int& r:depths) std::cin>>r;
    std::vector<Label> sides[2];
    for(auto& side:sides) {
        int len; std::cin>>len; side.resize(len);
        for(auto& l:side) std::cin>>l.q>>l.x>>l.y>>l.a>>l.b>>l.noise;
    }
    if(!std::cin) return 2;
    for(int r:depths) {
        int h=std::max(0,r-c), size=1<<r, lo=size-1, bot=(1<<h)-1;
        size_t total=sides[0].size()*sides[1].size();
        std::vector<unsigned char> marks(total);
        U witnesses=0, passing=0, noise_pass=0, signed_edges=0;
        auto pair_at=[&](const Label& l,int z) {
            int t=(z+l.q)&lo;
            return std::pair(l.x+(t^l.a), l.y+((t>>c)^l.b));
        };
        auto key=[&](const auto& pt) {return (U(pt.first&lo)<<h)|(pt.second&bot);};
        bool dense=r+h<=17;
        std::vector<int> heads(dense?size*(bot+1):0,-1),next(sides[1].size());
        std::unordered_map<U,int> sparse;
        std::vector<U> used; used.reserve(sides[1].size());
        std::vector<std::pair<int,int>> rv(sides[1].size());
        for(int z=0;z<size;++z) {
            for(int j=0;j<int(sides[1].size());++j) {
                rv[j]=pair_at(sides[1][j],z);
                auto v=key(rv[j]);
                if(dense) {next[j]=heads[v]; heads[v]=j; used.push_back(v);}
                else {auto [it,added]=sparse.emplace(v,j); next[j]=added?-1:it->second; it->second=j;}
            }
            for(int i=0;i<int(sides[0].size());++i) {
                const auto& l=sides[0][i]; auto pt=pair_at(l,z); auto v=key(pt);
                int first;
                if(dense) first=heads[v];
                else {auto it=sparse.find(v); first=it==sparse.end()?-1:it->second;}
                for(int j=first;j>=0;j=next[j]) {
                    auto& bits=marks[i*sides[1].size()+j];
                    ++witnesses; if(!bits) {++passing; bits=1;}
                    if(std::abs(l.noise-sides[1][j].noise)>W) continue;
                    if(!(bits&2)) {++noise_pass; bits|=2;}
                    if(r==k && !(bits&4) && pt==rv[j]) {++signed_edges; bits|=4;}
                }
            }
            if(dense) {for(U i:used) heads[i]=-1; used.clear();} else sparse.clear();
        }
        // Exhaust every pair and z at the small gate and a reproducible sample at native.
        int checks=0;
        for(size_t idx=0;idx<total;idx+=std::max<size_t>(1,total/47)) {
            const auto &l=sides[0][idx/sides[1].size()], &v=sides[1][idx%sides[1].size()];
            bool ok=false, signed_ok=false;
            for(int t=0;t<size;++t) {
                int u=(t+v.q-l.q)&lo;
                int dx=l.x+(t^l.a)-v.x-(u^v.a);
                int dy=l.y+((t>>c)^l.b)-v.y-((u>>c)^v.b);
                ok |= !(dx&lo) && !(dy&bot);
                signed_ok |= !dx && !dy && std::abs(l.noise-v.noise)<=W;
            }
            if (ok!=bool(marks[idx]&1) || (r==k && signed_ok!=bool(marks[idx]&4)))
                throw std::runtime_error("literal prefix mismatch");
            ++checks;
        }
        std::cout<<"{\"r\":"<<r<<",\"pairs\":"<<total<<",\"records\":"<<(sides[0].size()+sides[1].size())*size
          <<",\"witnesses\":"<<witnesses<<",\"passing\":"<<passing<<",\"noise_passing\":"<<noise_pass
          <<",\"signed_zero\":"<<signed_edges<<",\"direct_pair_checks\":"<<checks<<"}\n";
    }
}
