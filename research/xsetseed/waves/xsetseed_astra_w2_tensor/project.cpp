#include "../xsetseed_astra_comb1/common.hpp"
#include <immintrin.h>
#include <set>
using Pair=std::pair<U,U>;
U gather(U x,U sel){return _pext_u64(x,sel);}
U put(U x,U sel){return _pdep_u64(x,sel);}
U score(const Mix &f,U l,U h,bool isw){
    int free=f.n-std::popcount(l);
    bool flip=free>f.n/2;
    if(flip)std::swap(l,h);
    free=f.n-std::popcount(l);
    std::vector<U> bits(((U(1)<<free)+63)/64);
    U occupied=0;
    for(U i=0;i<=mask(f.n-free);i++){
        U fixed=put(i,l);
        std::fill(bits.begin(),bits.end(),0);
        for(U j=0;j<=mask(free);j++){
            U left=fixed|put(j,f.m^l);
            U u=isw?f.unw(left):f.unx(left);
            u+=flip?-G:G;
            U k=gather(isw?f.w(u):f.x(u),h);
            bits[k>>6]|=U(1)<<(k&63);
        }
        for(U q:bits)occupied+=std::popcount(q);
    }
    return occupied;
}
int main(int argc,char**argv){
    Mix f(std::stoi(argv[1]));std::string mode=argv[2];bool isw=std::stoi(argv[3]);
    if(mode=="all"){
        assert(f.n<=12);std::vector<unsigned> points(1<<f.n);
        for(U u=0;u<points.size();u++){
            U l=isw?f.w(u):f.x(u), h=isw?f.w(u+G):f.x(u+G);
            points[u]=l|(h<<f.n);
        }
        unsigned sel=f.m, last=unsigned(f.m)<<f.n, best=points.size(), witness=0,ties=0,total=0,nonbest=points.size(),nonmask=0,nonties=0;
        std::vector<U> seen((points.size()+63)/64);
        for(;;){
            std::fill(seen.begin(),seen.end(),0);
            for(unsigned v:points){unsigned q=_pext_u32(v,sel);seen[q>>6]|=U(1)<<(q&63);}
            unsigned count=0;for(auto v:seen)count+=std::popcount(v);
            ++total;if(count<best){best=count;witness=sel;ties=1;}else if(count==best)++ties;
            unsigned ll=sel&f.m,hh=sel>>f.n;
            if((ll&(ll+1)) || (hh&(hh+1))){
                if(count<nonbest){nonbest=count;nonmask=sel;nonties=1;}else if(count==nonbest)++nonties;
            }
            if(sel==last)break;
            unsigned c=sel&-sel,r=sel+c;sel=r|(((r^sel)>>2)/c);
        }
        std::cout<<f.n<<','<<isw<<','<<total<<','<<witness<<','<<best<<','<<ties<<','<<nonmask<<','<<nonbest<<','<<nonties<<'\n';return 0;
    }
    const int n=f.n;
    std::vector<U> pts;
    if(n<=24 && mode!="verify"){
        pts.resize(U(1)<<n);
        for(U u=0;u<pts.size();u++)pts[u]=(isw?f.w(u):f.x(u))|((isw?f.w(u+G):f.x(u+G))<<n);
    }
    U l,h;
    while(std::cin>>l>>h){
        assert(std::popcount(l)+std::popcount(h)==n);
        U count=0;
        if(pts.size()){
            std::vector<U> hits((pts.size()+63)/64);U sel=l|(h<<n);
            for(U p:pts){U v=gather(p,sel);hits[v>>6]|=U(1)<<(v&63);}
            for(U z:hits)count+=std::popcount(z);
        }else if(mode=="measure"){
            std::vector<U> hits(((U(1)<<n)+63)/64);U sel=l|(h<<n);
            for(U u=0;u<=f.m;u++){
                U q=(isw?f.w(u):f.x(u))|((isw?f.w(u+G):f.x(u+G))<<n);
                U v=gather(q,sel);hits[v>>6]|=U(1)<<(v&63);
            }
            for(U z:hits)count+=std::popcount(z);
        }else count=score(f,l,h,isw);
        std::cout<<n<<','<<isw<<','<<l<<','<<h<<','<<count<<std::endl;
    }
}
