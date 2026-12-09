#include "../deco_w4_mega_diamond_vein/rng.hpp"
#include "../deco_w1_free_chunk_lattice/lattice.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
extern "C" int fossil_biome(long long,int,int,int);
int main(int argc,char**argv){
    if(argc!=4)return 2;
    U d=strtoull(argv[1],nullptr,10);bool mixed=std::string(argv[2])=="fossil";
    Raw f(d+salt(1));bool has=gate(f,1);auto p=position(f,1);
    if(std::string(argv[3])=="filter"){
        int64_t target,w;int x,z;
        while(scanf("%ld%ld%d%d",&target,&w,&x,&z)==4){
            if(U(target)!=d || lattice::Coefficients::for_seed(w).forward(w,x,z)!=d)abort();
            if(has && fossil_biome(w,x*16+p.x,p.y,z*16+p.z))printf("%ld\t%ld\t%d\t%d\n",target,w,x,z);
        }
        return 0;
    }
    int want=atoi(argv[3]);if(want<1)return 2;
    if(mixed&&!has)return 2;
    auto emit=[&](U w,int x,int z){
        if(mixed && !fossil_biome(w,x*16+p.x,p.y,z*16+p.z))return;
        if(lattice::Coefficients::for_seed(w).forward(w,x,z)!=d)abort();
        printf("%ld\t%ld\t%d\t%d\n",int64_t(d),int64_t(w),x,z);--want;
    };
    emit(d,0,0);
    for(U i=1;want>0;i++){
        U w=d^(i<<4);
        auto q=lattice::Query::prepare(lattice::Coefficients::for_seed(w),1874997);
        for(auto c:q.enumerate(i,1874997)){emit(w,c.x,c.z);if(!want)break;}
    }
}
