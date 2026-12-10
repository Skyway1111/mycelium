#include "common.hpp"
#include <string>

void order(int n,int k,int basis,bool exhaustive) {
    Mix m(n);
    std::mt19937_64 rng(0xb1a2f847ULL+n);
    int samples=3*n+32;
    std::vector<U> starts(samples);
    for(auto& x:starts)x=rng()&m.mask;
    std::vector<Wide> table;
    if(exhaustive) {
        table.resize(U(1)<<n);
        for(U x=0;x<table.size();++x)table[x]=m.graph(m.seed(x,basis));
    }
    U failures=0, invfails=0, rightfails=0, sets=0; int minrank=2*n;
    std::vector<U> masks;
    auto build=[&](auto&& self,int bottom,U mask,int left)->void{
        if(!left){masks.push_back(mask);return;}
        for(int j=bottom;j<=n-left;++j)self(self,j+1,mask|(U(1)<<j),left-1);
    };
    build(build,0,0,k);
    #pragma omp parallel for reduction(+:failures,invfails,rightfails,sets) reduction(min:minrank) schedule(static)
    for(size_t l=0;l<masks.size();++l) {
        U mask=masks[l];
        std::array<U,16> vertices{};int nv=1;
        for(U bits=mask;bits;bits&=bits-1){
            U bit=bits&-bits;
            for(int i=0;i<nv;++i)vertices[nv+i]=vertices[i]^bit;
            nv*=2;
        }
        Basis span,ls,rs;
        auto witness=[&](U s) {
            Wide delta=0;
            for(int v=0;v<nv;++v)
                delta^=exhaustive?table[s^vertices[v]]:m.graph(m.seed(s^vertices[v],basis));
            if(span.add(delta)){ls.add(U(delta));rs.add(U(delta>>64));}
        };
        if(exhaustive){
            U free=m.mask^mask;
            for(U s=free;;s=(s-1)&free){witness(s);if(!s)break;}
        }else{
            for(U s:starts){witness(s);if(span.size>n)break;}
        }
        ++sets; minrank=std::min(minrank,span.size);
        rightfails+=span.size<=n && !(ls.size==0 && span.size==n);
        failures+=span.size<=n;invfails+=span.size<=std::min(ls.size,rs.size);
    }
    std::cout<<"order "<<n<<" "<<k<<" "<<basis<<" "<<exhaustive<<" "<<sets<<" "<<minrank<<" "<<failures<<" "<<invfails<<" "<<rightfails<<"\n";
}
int main(int argc,char**argv){
    if(argc!=4&&argc!=5)return 2;
    int n=std::stoi(argv[1]),k=std::stoi(argv[2]),last=std::stoi(argv[3]);
    for(int b=0;b<=last;++b)order(n,k,b,argc==5);
}
