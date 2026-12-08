#include <cuda_runtime.h>
#include <bit>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#define CK(v) do{auto e=(v);if(e!=cudaSuccess){puts(cudaGetErrorString(e));return 1;}}while(0)
template<int mode>__global__ void probe(const unsigned *src,unsigned *dst){
    unsigned a=src[0],b=src[1],c=src[2],d=src[3],e=src[4],f=src[5],out[4]{};
    #define ISSUE(op) asm volatile(op " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};" \
        :"=r"(out[0]),"=r"(out[1]),"=r"(out[2]),"=r"(out[3]):"r"(a),"r"(b),"r"(c),"r"(d),"r"(e),"r"(f),"r"(0))
    if constexpr(mode==0){ISSUE("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc");}
    if constexpr(mode==1){ISSUE("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc");}
    if constexpr(mode==2){ISSUE("mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32");}
    #pragma unroll
    for(int j=0;j<4;j++)dst[4*threadIdx.x+j]=out[j];
}
int main(){
    unsigned h[6]={0x2c71f422,0xa532f931,0x10037252,0x75bc2165,0x3bb2d946,0x714b4bbe},*in,*out;
    CK(cudaMalloc(&in,sizeof(h)));CK(cudaMalloc(&out,128*4));CK(cudaMemcpy(in,h,sizeof(h),cudaMemcpyHostToDevice));
    for(int m=0;m<3;m++){
        if(m==0)probe<0><<<1,32>>>(in,out);else if(m==1)probe<1><<<1,32>>>(in,out);else probe<2><<<1,32>>>(in,out);
        unsigned actual[128];CK(cudaMemcpy(actual,out,sizeof(actual),cudaMemcpyDeviceToHost));
        auto dot=[&](unsigned a,unsigned b){if(m==0)return std::popcount(a&b);if(m==1)return std::popcount(a^b);
            int v=0;for(int j=0;j<32;j+=4)v+=((a>>j)&15)*((b>>j)&15);return v;};
        for(int i=0;i<128;i++){int r=(i%4)/2;
            if(actual[i]!=4*(dot(h[r],h[4])+dot(h[2+r],h[5])))return 1;}
        printf("%d,128,%u,%u\n",m,actual[0],actual[2]);
    }CK(cudaFree(out));CK(cudaFree(in));
}
