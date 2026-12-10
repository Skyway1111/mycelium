#include "../xsetseed_astra_comb1/common.hpp"
#include <immintrin.h>
#include <memory>
#include <cstring>
#include <omp.h>
using H=uint16_t;
void add_sat(H* dst,const H* src,unsigned len){
    unsigned i=0;
    for(;i+32<=len;i+=32)_mm512_storeu_si512(dst+i,_mm512_adds_epu16(_mm512_loadu_si512(dst+i),_mm512_loadu_si512(src+i)));
    for(;i<len;i++)dst[i]=std::min(65535,int(dst[i])+int(src[i]));
}
unsigned upper(H x){return x<32768?x:32768u+4u*(x-32768u);}
H pack(unsigned n){return n<32768?n:std::min(65535u,32768u+(n-32768u+3u)/4u);}
void add_upper(H* dst,const H* src,unsigned len){
    #pragma omp simd
    for(unsigned i=0;i<len;i++)dst[i]=pack(upper(dst[i])+upper(src[i]));
}
U needed(unsigned n,unsigned occupied){U q=n/occupied;return q*n-(q*(q+1)/2)*occupied;}
int main(int argc,char**argv){
    int n=std::stoi(argv[1]),w=std::stoi(argv[2]);unsigned target=std::stoul(argv[3]);bool nonprefix=argc>4;assert(n<=16 && n>=6);
    unsigned N=1u<<n;Mix f(n);std::vector<unsigned> mate(N),pts(N);
    for(unsigned u=0;u<N;u++){unsigned x=w?f.w(u):f.x(u),y=w?f.w(u+G):f.x(u+G);mate[x]=y;pts[u]=x|(y<<n);}
    auto st=Clock::now();std::unique_ptr<H[]> table(new H[size_t(N)*N]());
    #pragma omp parallel for schedule(static)
    for(unsigned d=1;d<N;d++){
        H*row=table.get()+size_t(N)*d;unsigned bit=std::bit_floor(d);
        for(unsigned b=0;b<N;b+=2*bit)for(unsigned u=b;u<b+bit;u++)row[mate[u]^mate[u^d]]++;
        for(unsigned z=1;z<N;z*=2)for(unsigned j=0;j<N;j+=2*z)add_sat(row+j+z,row+j,z);
    }
    std::cerr<<"right zeta "<<seconds(st)<<std::endl;
    for(unsigned z=1;z<N;z*=2){
        #pragma omp parallel for schedule(static)
        for(unsigned j=0;j<N/2;j++){
            unsigned l=(j/z)*2*z+j%z;H*src=table.get()+size_t(N)*l;add_upper(src+size_t(N)*z,src,N);
        }
    }
    std::cerr<<"both zetas "<<seconds(st)<<std::endl;
    U total=0,candidates=0,ties=0;unsigned best=target,witness=0;
    std::vector<std::vector<unsigned>> bysize(n+1);
    for(unsigned a=0;a<N;a++)bysize[std::popcount(a)].push_back(a);
    unsigned threshold=std::min<U>(upper(65535),needed(N,target));
    #pragma omp parallel
    {
        std::vector<U> bitmap((N+63)/64);unsigned mine=target,myw=0;U eq=0,nmask=0,tested=0;
        #pragma omp for schedule(dynamic,32)
        for(unsigned dl=0;dl<N;dl++)for(unsigned dh:bysize[n-std::popcount(dl)]){
            unsigned lmask=N-1-dl,hmask=N-1-dh;
            if(nonprefix && !(lmask&(lmask+1)) && !(hmask&(hmask+1)))continue;
            nmask++;
            if(upper(table[size_t(N)*dl+dh])<threshold)continue;
            tested++;unsigned sel=(N-1-dl)|((N-1-dh)<<n);
            std::fill(bitmap.begin(),bitmap.end(),0);
            unsigned val=0,start=0;
            for(unsigned end:{N/2,N}){
                for(unsigned i=start;i<end;i++){unsigned q=_pext_u32(pts[i],sel);bitmap[q>>6]|=U(1)<<(q&63);}
                val=0;for(U q:bitmap)val+=std::popcount(q);
                if(val>mine)break;
                start=end;
            }
            if(val<mine){mine=val;eq=0;}
            if(val==mine){eq++;myw=sel;}
        }
        #pragma omp critical
        {
            total+=nmask;candidates+=tested;
            if(mine<best){best=mine;ties=0;}
            if(mine==best && eq){ties+=eq;witness=myw;}
        }
    }
    assert(ties>0);
    std::cout<<n<<','<<w<<','<<target<<','<<total<<','<<candidates<<','<<best<<','<<witness<<','<<ties<<','<<seconds(st)<<std::endl;
}
