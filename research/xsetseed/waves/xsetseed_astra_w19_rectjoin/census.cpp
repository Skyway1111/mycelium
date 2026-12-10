// Count all-entry relation edges for every joint stride by the four-state subset transfer.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
using Count = std::uint64_t;
using Vector = std::array<Count,16>;
using Table = std::array<std::array<std::array<int,4>,16>,4>;
using Big = unsigned __int128;
struct Total { Count patterns=0, stars=0, minimum=~Count(0), maximum=0; };
std::array<Total,14> totals{};
Table transition{};
int limit;

void visit(int len, const Vector& counts) {
    Count edges=0;
    for(int q=1;q<16;++q) edges+=counts[q];
    auto& t=totals[len];
    ++t.patterns;
    t.minimum=std::min(t.minimum,edges);
    t.maximum=std::max(t.maximum,edges);
    if(Big(edges)*edges*edges*edges*edges < (Big(1)<<(7*len))) ++t.stars;
    if(len==limit) return;
    for(int stride=0;stride<4;++stride) {
        Vector next{};
        for(int q=1;q<16;++q) if(counts[q]) {
            for(int dest:transition[stride][q]) if(dest) next[dest]+=counts[q];
        }
        visit(len+1,next);
    }
}
int main(int argc,char** argv) {
    limit=argc==2?std::atoi(argv[1]):12;
    if(limit<1 || limit>12) return 1;
    for(int stride=0;stride<4;++stride) for(int q=1;q<16;++q) {
        int g=stride&1,h=stride>>1;
        for(int c=0;c<4;++c) if(q&(1<<c)) for(int x:{0,1}) for(int y:{0,1}) {
            int u=x+g+(c&1),v=y+h+(c>>1);
            transition[stride][q][(x^y)|(((u^v)&1)<<1)] |= 1<<((u>>1)|((v>>1)<<1));
        }
    }
    Vector start{}; start[15]=1;
    visit(0,start);
    std::cout<<"L,patterns,qualifying_stars,min_edges,max_edges\n";
    for(int i=2;i<=limit;++i) {
        const auto& t=totals[i];
        std::cout<<i<<','<<t.patterns<<','<<t.stars<<','<<t.minimum<<','<<t.maximum<<'\n';
    }
}
