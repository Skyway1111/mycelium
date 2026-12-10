#include "common.hpp"
#include <sys/mman.h>
#include <string>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

void correlation(int n,int beta,int aa=-1,int bb=-1){
    Mix m(n);
    if(aa>=0){m.a=aa;m.b=bb;}
    int p=std::bit_width(unsigned(beta)), bits=m.b+p, gap=m.a-bits;
    assert(gap>=0 && m.a+bits<=n && m.a<=30 && p<=8);
    U N=U(1)<<bits, denom=U(1)<<(m.a+bits);
    const size_t space=4*N*sizeof(int32_t);
    auto* states=static_cast<int32_t*>(mmap(nullptr,space,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
    assert(states!=MAP_FAILED);madvise(states,space,MADV_HUGEPAGE);
    auto f_low=[&](U z){U y=K1*z&m.mask;return int(K2*(y^(y>>m.b)) & low(p));};
    std::vector<int64_t> bins(1<<p);
    int gg=(G>>bits)&low(gap);
    for(int high_start=0;high_start<2;++high_start){
        #pragma omp parallel for schedule(static)
        for(U z=0;z<N;++z){
            int sign=1-2*int(parity(f_low(z)&beta));
            for(int c=0;c<4;++c){
                int weight=gg+(c&1);
                if(!high_start)weight=(1<<gap)-weight;
                states[4*z+c]=sign*weight;
            }
        }
        for(int i=bits-1;i>=0;--i){
            U h=U(1)<<i;
            int g=(G>>i)&1,k=(G>>(m.a+i))&1;
            alignas(32) int source0[8],source1[8];
            for(int c=0;c<4;++c)for(int v=0;v<2;++v)for(int l=0;l<2;++l){
                int upper=l^v, a=l+g+(c&1), b=upper+k+(c>>1);
                int next=(a>>1)|((b>>1)<<1), vx=(a^b)&1;
                (l?source1:source0)[4*v+c]=4*vx+next;
            }
            #if defined(__AVX2__)
            auto aidx=_mm256_load_si256(reinterpret_cast<const __m256i*>(source0));
            auto bidx=_mm256_load_si256(reinterpret_cast<const __m256i*>(source1));
            #endif
            #pragma omp parallel for schedule(static)
            for(U flat=0;flat<N/2;++flat){
                U pos=2*(flat&~(h-1))+(flat&(h-1));
                auto *lo=states+4*pos,*hi=states+4*(pos+h);
                #if defined(__AVX2__)
                auto x=_mm_load_si128(reinterpret_cast<const __m128i*>(lo));
                auto y=_mm_load_si128(reinterpret_cast<const __m128i*>(hi));
                auto old=_mm256_inserti128_si256(_mm256_castsi128_si256(x),y,1);
                auto result=_mm256_add_epi32(_mm256_permutevar8x32_epi32(old,aidx),_mm256_permutevar8x32_epi32(old,bidx));
                _mm_store_si128(reinterpret_cast<__m128i*>(lo),_mm256_castsi256_si128(result));
                _mm_store_si128(reinterpret_cast<__m128i*>(hi),_mm256_extracti128_si256(result,1));
                #else
                int32_t old[8];
                std::copy_n(lo,4,old);std::copy_n(hi,4,old+4);
                for(int j=0;j<4;++j){
                    lo[j]=old[source0[j]]+old[source1[j]];
                    hi[j]=old[source0[4+j]]+old[source1[4+j]];
                }
                #endif
            }
        }
        #pragma omp parallel
        {
            std::vector<int64_t> local(1<<p);
            #pragma omp for schedule(static)
            for(U z=0;z<N;++z)local[f_low(z)]+=states[4*z+2*high_start];
            #pragma omp critical
            for(int a=0;a<(1<<p);++a)bins[a]+=local[a];
        }
    }
    munmap(states,space);
    for(int alpha=0;alpha<(1<<p);++alpha){
        int64_t sum=0;
        for(int v=0;v<(1<<p);++v)sum+=(parity(v&alpha)?-1:1)*bins[v];
        if(n<=32){
            int64_t brute=0;
            #pragma omp parallel for reduction(+:brute) schedule(static)
            for(U u=0;u<(U(1)<<n);++u){
                auto l=m.f(u),r=m.f((u+G)&m.mask);
                brute+=1-2*int(parity((l&alpha)^(r&beta)));
            }
            assert(brute==sum*int64_t(U(1)<<(n-m.a-bits)));
        }
        if(int(std::bit_width(unsigned(alpha)))!=p && p<=n-m.a-m.b)assert(sum==0);
        std::cout<<(aa<0?"lane ":"lanecheck ")<<n<<" "<<alpha<<" "<<beta<<" "<<sum<<" "<<denom<<std::endl;
    }
}
int main(int argc,char**argv){
    if(argc<2)return 2;
    if(std::string(argv[1])=="smoke"){
        for(int b=1;b<8;++b){correlation(16,b,8,4);correlation(20,b,9,6);}
    }else{
        if(argc<3)return 2;
        int n=std::stoi(argv[1]);for(int i=2;i<argc;++i)correlation(n,std::stoi(argv[i]));
    }
}
