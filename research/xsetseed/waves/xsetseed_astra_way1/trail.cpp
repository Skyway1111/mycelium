#include <bit>
#include <cstdint>
#include <cstdio>
#include <random>
using U=uint64_t;
constexpr U K=0x94d049bb133111ebULL,K1=0xbf58476d1ce4e5b9ULL;
struct Signed { U mask,neg; };
Signed naf(U d){
    U m=0,neg=0;
    for(int i=0;d && i<64;++i){
        if(d&1){
            m|=U(1)<<i;
            if((d&3)==3 && i<63){neg|=U(1)<<i;d=(d>>1)+1;continue;}
        }
        d>>=1;
    }
    return {m,neg};
}
int main(){
    std::mt19937_64 rng(792483);
    int best=19;
    for(int sample=0;sample<2000000;++sample){
        U D=0x9e3779b900000000ULL+(rng()&((1ULL<<30)-1));
        U delta=D*K1;
        auto [m,neg]=naf(delta);
        U h=m^(m>>27);
        if(std::popcount(m)+std::popcount(h)>36)continue;
        U piv[64]={},pm=0;
        auto insert=[&](U x){
            while(x){
                int i=63-std::countl_zero(x);
                if(!piv[i]){piv[i]=x;pm|=U(1)<<i;break;}
                x^=piv[i];
            }
        };
        for(int i=0;i<64;++i){
            U e=U(1)<<i;
            if(m&e)insert(e^(e<<27)^(e<<54));
            if(h&e)insert(e);
        }
        if(pm>>63)continue;
        for(int trial=0;trial<42;++trial){
            U y=(rng()&~m)|neg,w=y^(y>>27);
            U dx=K*((w^h)-w);
            auto [mx,nx]=naf(dx);
            if(((mx&pm)>>32)||(mx>>63))continue;
            int bits=63-std::popcount(pm)-std::popcount(mx);
            if(bits>best){
                best=bits;
                printf("{\"D\":\"%016lx\",\"delta\":\"%016lx\",\"y_mask\":\"%016lx\",\"y_negative\":\"%016lx\",\"w_mask\":\"%016lx\",\"w_fixed\":\"%016lx\",\"x_mask\":\"%016lx\",\"x_negative\":\"%016lx\",\"free_bits\":%d,\"sample\":%d}\n",D,delta,m,neg,h,w&h,mx,nx,bits,sample);
                fflush(stdout);
            }
        }
    }
}
