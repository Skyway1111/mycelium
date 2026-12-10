#include "common.hpp"
#include <chrono>
#include <string>
struct Entry{U tag;int idx;};
int main(int argc,char**argv){
    if(argc!=6)return 2;
    int n=atoi(argv[1]),k=atoi(argv[2]),p=atoi(argv[3]);U seed=strtoull(argv[4],0,0);std::string family=argv[5];
    if(n<12||n>64||p>n||p>36||k<1||k>8||p<2*k)return 2;
    Model f(n);auto b=random_matrix(n,seed);Basis regular{};
    for(int i=0;i<n;i++)regular[i]={1ull<<i,family=="identity"?1ull<<i:b.col[i]};
    Split g(n,k,regular);Phase phase(n,k);
    U plant=randword(seed)&f.m;Pair initial{f.f(plant+G),f.f(plant)};
    int w=1<<(k-g.shared),repeat=1<<g.shared;
    std::vector<Pair> pp(w),qq(w),cc(repeat);std::vector<Entry> list(w);
    for(int i=0;i<w;i++){pp[i]=at(g.axes,U(i)<<g.shared);qq[i]=at(g.axes,U(i)<<k);}
    for(int i=0;i<repeat;i++)cc[i]=at(g.axes,i);
    U blocks=1ull<<(p-g.inner),leaves=0,strip0=0,rect0=0;
    std::vector<U> hits,reference;Pair base=initial;
    auto now=[](){return std::chrono::steady_clock::now();};auto begin=now();
    for(U o=0;o<blocks;o++){
        for(int i=0;i<w;i++)list[i]={phase.tag(f,base.l^pp[i].l),i};
        std::sort(list.begin(),list.end(),[](Entry x,Entry y){return x.tag<y.tag;});
        U old=leaves;
        for(int j=0;j<w;j++){
            U center=(phase.tag(f,base.h^qq[j].h)-phase.q*G)&phase.m,last=leaves;
            auto emit=[&](U lo,U hi){
                auto e=std::lower_bound(list.begin(),list.end(),lo,[](Entry ent,U key){return ent.tag<key;});
                for(;e!=list.end()&&e->tag<=hi;++e){Pair pair=base^pp[e->idx]^qq[j];
                    for(auto common:cc){Pair leaf=pair^common;leaves++;U u=f.u(leaf.l);if(f.f(u+G)==leaf.h)hits.push_back(u);}
                }
            };
            if(phase.rad>phase.m/2)emit(0,phase.m);else{
                U lo=(center-phase.rad)&phase.m,hi=(center+phase.rad)&phase.m;
                if(lo<=hi)emit(lo,hi);else{emit(0,hi);emit(lo,phase.m);}
            }
            strip0+=(leaves==last);
        }
        rect0+=(leaves==old);if(o+1<blocks)base=base^g.axes[g.inner+std::countr_zero(o+1)];
    }
    double s=std::chrono::duration<double>(now()-begin).count();
    if(p==n){
        U lut[8][256]{};
        for(int j=0;j<(n+7)/8;j++)for(int i=1;i<256;i++)lut[j][i]=lut[j][i&(i-1)]^regular[8*j+std::countr_zero(unsigned(i))].l;
        auto apply=[&](U h){U out=0;for(int j=0;j<(n+7)/8;j++)out^=lut[j][(h>>(8*j))&255];return out;};
        U target=initial.l^apply(initial.h);
        for(U u=0;u<(1ull<<n);u++)if((f.f(u)^apply(f.f(u+G)))==target)reference.push_back(u);
    }else{
        base=initial;for(U i=0;i<(1ull<<p);i++){
            U u=(f.u(base.h)-G)&f.m;if(f.f(u)==base.l)reference.push_back(u);
            if(i+1<(1ull<<p))base=base^g.axes[std::countr_zero(i+1)];
        }
    }
    std::sort(hits.begin(),hits.end());std::sort(reference.begin(),reference.end());
    if(hits!=reference||!std::binary_search(hits.begin(),hits.end(),plant))throw std::runtime_error("join and exhaustive disagree");
    printf("{\"n\":%d,\"p\":%d,\"k\":%d,\"seed\":%s,\"family\":\"%s\",\"shared\":%d,\"blocks\":%llu,\"empty_blocks\":%llu,\"strips\":%llu,\"empty_strips\":%llu,\"anchors\":%llu,\"leaves\":%llu,\"hits\":%zu,\"seconds\":%.9g}\n",n,p,k,argv[4],family.c_str(),g.shared,blocks,rect0,blocks*w,strip0,2*blocks*w,leaves,hits.size(),s);
}
