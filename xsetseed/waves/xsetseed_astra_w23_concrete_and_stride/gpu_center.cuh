#include "displacement.hpp"
#include <filesystem>

__device__ unsigned short dcBucket[1<<19],dcList[31744],dcOffsets[244];
__device__ int2 dcRange[1350];
__device__ unsigned char dcBorrow[128][256];
__device__ U dcPreComplete,dcEquality;

void setupCenter() {
    const auto file=std::filesystem::canonical("/proc/self/exe").parent_path().parent_path()/"displacement.bin";
    Displacements physical(file.string());
    CK(cudaMemcpyToSymbol(dcList,physical.ids.data(),sizeof(dcList)));
    CK(cudaMemcpyToSymbol(dcOffsets,physical.starts.data(),sizeof(dcOffsets)));
    CK(cudaMemcpyToSymbol(dcRange,physical.ranges.data(),sizeof(dcRange)));
    constexpr U mod=(1ull<<58)-1,w=2*((1ull<<34)-1);
    std::vector<unsigned short> tab(1<<19);
    for(int a=-63;a<=63;++a)for(int b=-63;b<=63;++b){
        U c=I1*((U(a)<<31)+(U(b)<<4));
        unsigned l=((c-w)&mod)>>39,h=((c+w)&mod)>>39;
        for(unsigned j=l;;j=(j+1)&((1u<<19)-1)){
            if(tab[j])throw std::runtime_error("overlapping center buckets");
            tab[j]=(unsigned(a+63)<<7)+unsigned(b+63)+1;
            if(j==h)break;
        }
    }
    CK(cudaMemcpyToSymbol(dcBucket,tab.data(),sizeof(dcBucket)));
    unsigned char next[128][256]{};
    for(int gh=0;gh<4;gh++)for(int gl=0;gl<4;gl++)for(int word=0;word<8;word++){
        auto &row=next[8*(4*gh+gl)+word];
        for(int c=0;c<8;c++)for(unsigned h:{0u,1u})for(unsigned l:{0u,1u}){
            unsigned u=7*h^gh,v=7*l^gl;
            if((u^v^c)!=unsigned(word))continue;
            unsigned b=((~u&(v|c))|(v&c))&7;
            row[1<<c]|=1u<<b;
        }
        for(unsigned m=1;m<256;m++)row[m]=row[m&-m]|row[m&(m-1)];
    }
    CK(cudaMemcpyToSymbol(dcBorrow,next,sizeof(next)));
}

__device__ __forceinline__ bool fullDelta(unsigned x,U delta){
    if(delta+23610424336ull>49392123888ull)return false;
    int z=static_cast<long long>(delta)>>10;
    unsigned id=dcList[((15+(x&15))<<10)|(unsigned(delta)&1023)];
    for(unsigned j=dcOffsets[id],end=dcOffsets[id+1];j<end;++j){
        int2 r=dcRange[j];if(z<r.x)return false;if(z<=r.y)return true;
    }
    return false;
}

template<bool stats>
__device__ __noinline__ void centerVerify(Pair pair,Output* out){
    constexpr U p=(1ull<<58)-1,w=2*((1ull<<34)-1),keep=p&~(63ull<<31)&~(63ull<<4);
    U zh=I2*pair.h&p,zl=I2*pair.l&p;
    U h=zh^(zh>>27)^(zh>>54),l=zl^(zl>>27)^(zl>>54);
    U left=I1*(l&keep),v=I1*(h&keep)-left-G;
    unsigned enc=dcBucket[((-v)&p)>>39];
    if(!enc)return;
    int a=int((enc-1)>>7)-63,b=int((enc-1)&127)-63;
    U raw=v+I1*((U(a)<<31)+(U(b)<<4));
    U err=((raw+w)&p)-w;
    if(!fullDelta(unsigned(left),err))return;
    unsigned top=unsigned(((err-raw)>>58)*K1)&63,states=1;
    #pragma unroll
    for(unsigned i=0;i<6;i++){
        unsigned gh=((h>>(31+i)&1)<<1)|(h>>(4+i)&1),gl=((l>>(31+i)&1)<<1)|(l>>(4+i)&1);
        unsigned word=((top>>i&1)<<2)|((unsigned(a)>>i&1)<<1)|(unsigned(b)>>i&1);
        states=dcBorrow[8*(4*gh+gl)+word][states];
        if(!states)return;
    }
    unsigned sign=2*(a<0)+(b<0);
    if(!(states&(17u<<sign)))return;
    if constexpr(stats)atomicAdd(&dcPreComplete,1ull);
    U x=I1*mid(pair.l),y=I1*mid(pair.h);
    if(!fullDelta(unsigned(x),y-x-G))return;
    if constexpr(stats)atomicAdd(&dcEquality,1ull);
    U u=undo(x);
    if(undo(y)==u+G){U pos=atomicAdd(&out->count,1ull);if(pos<256)out->seeds[pos]=u;}
}
