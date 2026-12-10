// Maximal signed block-image sizes at every fixed modular increment vector.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using U=uint64_t;
using Vector=std::vector<U>;
struct Step {int dest, weight;};
struct Transfer {
    int e, sides;
    std::vector<int> states{1};
    std::vector<std::vector<std::vector<Step>>> moves;

    Transfer(int lanes):e(lanes),sides(1<<lanes),moves(sides) {
        std::array<int,256> index{}; index.fill(-1); index[1]=0;
        for (size_t z=0;z<states.size();++z) for(int d=0;d<sides;++d) {
            std::array<int,256> counts{};
            for(int a=0;a<sides;a+=2) for(int b=0;b<sides;b+=2) {
                int dest=0;
                for(int s=0;s<sides;++s) if(states[z]>>s&1) for(int l=0;l<2;++l) {
                    int h=l^((s^d)&1);
                    int low=(l?sides-1:0)^a, high=(h?sides-1:0)^b;
                    if((low^high^s)!=d) continue;
                    int borrow=((~high&low)|(~high&s)|(low&s))&(sides-1);
                    dest |= 1<<borrow;
                }
                if(dest) ++counts[dest];
            }
            moves[d].emplace_back();
            for(int next=1;next<256;++next) if(counts[next]) {
                if(index[next]<0) {index[next]=int(states.size());states.push_back(next);}
                moves[d].back().push_back({index[next],counts[next]});
            }
        }
    }
    std::vector<Vector> halves(int width,bool suffix) const {
        Vector init(states.size());
        if(suffix) for(size_t i=0;i<states.size();++i) init[i]=std::popcount(unsigned(states[i]));
        else init[0]=1;
        std::vector<Vector> level{init};
        for(int j=0;j<width;++j) {
            std::vector<Vector> next(level.size()*sides,Vector(states.size()));
            for(size_t code=0;code<level.size();++code) for(int d=0;d<sides;++d) {
                size_t key=suffix ? code*sides+d : d*level.size()+code;
                auto& v=next[key];
                for(size_t i=0;i<states.size();++i) for(auto [t,w]:moves[d][i]) {
                    if(suffix) v[i]+=level[code][t]*w;
                    else v[t]+=level[code][i]*w;
                }
            }
            level=std::move(next);
        }
        return level;
    }
    void measure(int r) const {
        int f=r/2, D=1<<r;
        auto low=halves(f,false), high=halves(r-f,true);
        std::vector<U> spread(D/2+1);
        for(int x=1;x<=D/2;++x) spread[x]=(spread[x/2]<<e)|(x&1);
        int cut=e*f, mask=(1<<cut)-1;
        U best=0; std::array<int,3> winner{}; U tried=0;
        for(int a=0;a<=D/2;++a) for(int b=a;b<=D/2;++b)
            for(int c=(e==3?b:0);c<=(e==3?D/2:0);++c) {
                U code=spread[a]+2*spread[b]+4*spread[c];
                auto& u=low[code&mask]; auto& v=high[code>>cut];
                U sum=0;
                for(size_t i=0;i<u.size();++i) sum+=u[i]*v[i];
                if(sum>best) {best=sum;winner={a,b,c};}
                ++tried;
            }
        U domain=U(1)<<(r*e);
        if(r==6 && (e==2 ? best*2048!=959*domain : best*32768!=29615*domain))
            throw std::runtime_error("six-bit signed maximum mismatch");
        std::cout<<"{\"lanes\":"<<e<<",\"r\":"<<r<<",\"states\":"<<states.size()
                 <<",\"increments_tested\":"<<tried<<",\"max_images\":"<<best<<",\"domain\":"<<domain
                 <<",\"increment\":["<<winner[0]<<","<<winner[1];
        if(e==3) std::cout<<","<<winner[2];
        std::cout<<"]}"<<std::endl;
    }
};
int main(int argc,char** argv) {
    int last=argc>1?std::stoi(argv[1]):10;
    if(last<1||last>11) return 2;
    for(int e:{2,3}) {Transfer mat(e); for(int r=1;r<=last;++r) mat.measure(r);}
}
