#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#include "coarse_prefix.hpp"
constexpr W K1=0xbf58476d1ce4e5b9ULL,G=0x9e3779b97f4a7c15ULL;
constexpr W K2=0x94d049bb133111ebULL;

struct Solver {
    int n,b,p,q,r;
    W mask,t,onlyL=0,onlyH=0,both,origin,free,delta,inv=1;
    W fixedL=0,fixedH=0,tagL=0,tagH=0,leaves=0,checks=0;
    std::vector<W> found,oracle,seeds,rawOracle;
    W inv1=1;
    Solver(int width,int rr,int family):n(width),b((27*n+32)/64),p(n-(n-b)/2),q(n-p),
        r(rr<0?b+q:rr),mask(low(n)){
        std::mt19937_64 gen(4523+width+177*family+r);
        W planted=gen()&mask;
        for(int i=0;i<n;++i) {
            if(family && i%4==0) onlyL|=W(1)<<i;
            if(family && i%4==1) onlyH|=W(1)<<i;
        }
        both=mask&~(onlyL|onlyH);
        for(int i=0;i<6;++i) {inv*=2-K2*inv;inv1*=2-K1*inv1;}
        W xp=output(first(planted)),yp=output(first((planted+G)&mask));
        t=(xp&onlyL)|(yp&onlyH)|((xp^yp)&both);
        origin=(xp&~onlyL)|(yp&onlyL);
        free=n==64 ? low(18)<<(p-8):mask;
        auto [x,y]=graph(origin);
        delta=(middle(y)-middle(x))&low(r);
        if(n==64) {
            fixedL=low(p-8);fixedH=low(q);
            tagL=inv*x&fixedL;tagH=inv*y&fixedH;
        }
    }
    std::pair<W,W> graph(W z) const {
        return {(t&onlyL)|(z&mask&~onlyL),(z&onlyL)|(t&onlyH)|((z^t)&both)};
    }
    W first(W x) const {int a=(30*n+32)/64;return K1*(x^(x>>a))&mask;}
    W output(W y) const {return K2*(y^(y>>b))&mask;}
    W middle(W x) const {return invshift(inv*x&mask,b);}
    bool passes(W z) const {auto [x,y]=graph(z);return ((middle(y)-middle(x))&low(r))==delta;}
    void lift(W l,W h){
        ++leaves;
        W x=K2*l&low(p),y=K2*h&low(q);
        if(((x^t)&onlyL&low(p)) || ((y^t)&onlyH&low(q))) return;
        W xl=low(p)&~onlyL, yr=low(q)&~onlyH;
        W right=(y^(t&both))&yr;
        if((x^right)&xl&yr) return;
        W known=xl|yr, val=(x&xl)|right;
        if((origin^val)&known&~free) return;
        W base=(origin&~free)|(val&known);
        subwords(free&~known,[&](W tail){
            ++checks;
            W z=base|tail;
            if(passes(z)) {
                found.push_back(z);
                auto [xx,yy]=graph(z);
                W raw=invshift(middle(xx)*inv1&mask,(30*n+32)/64);
                if(output(first((raw+G)&mask))==yy) seeds.push_back(raw);
            }
        });
    }
    bool audit(int family){
        generate_prefixes(n,b,r,delta,fixedL,tagL,fixedH,tagH,[&](W l,W h){lift(l,h);});
        subwords(free,[&](W v){
            W z=(origin&~free)|v;
            if(passes(z))oracle.push_back(z);
        });
        if(n<64) {
            for(W u=0;u<=mask;++u){
                W yl=first(u),yh=first((u+G)&mask);
                W x=output(yl),y=output(yh);
                if((((yh-yl)&low(r))==delta) && ((x&onlyL)|(y&onlyH)|((x^y)&both))==t) rawOracle.push_back(u);
            }
        } else {
            subwords(free,[&](W v){
                auto [x,y]=graph((origin&~free)|v);
                W raw=invshift(middle(x)*inv1&mask,(30*n+32)/64);
                W yl=first(raw),yh=first((raw+G)&mask);
                if(output(yl)==x && output(yh)==y && ((yh-yl)&low(r))==delta) rawOracle.push_back(raw);
            });
        }
        std::sort(seeds.begin(),seeds.end());std::sort(rawOracle.begin(),rawOracle.end());
        std::sort(found.begin(),found.end());std::sort(oracle.begin(),oracle.end());
        unsigned rankL=n-std::popcount(onlyH),rankH=n-std::popcount(onlyL);
        std::cout<<"{\"n\":"<<n<<",\"p\":"<<p<<",\"q\":"<<q<<",\"r\":"<<r<<",\"matrix_family\":"<<family
                 <<",\"observation_half_ranks\":["<<rankL<<","<<rankH<<"],\"graph_dimension\":"<<std::popcount(free)
                 <<",\"prefix_pairs\":"<<leaves<<",\"graph_candidates\":"<<checks<<",\"solutions\":"<<found.size()
                 <<",\"two_round_seeds\":"<<seeds.size()<<",\"oracle_equal\":"<<(found==oracle && seeds==rawOracle?"true":"false")<<"}\n";
        return found==oracle && seeds==rawOracle && !seeds.empty();
    }
};
int main(int argc,char** argv){
    if(argc!=4)return 2;
    int n=std::atoi(argv[1]),r=std::atoi(argv[2]),family=std::atoi(argv[3]);
    Solver solver(n,r,family);return solver.audit(family)?0:1;
}
