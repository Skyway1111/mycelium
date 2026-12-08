#include "kernel.cuh"
#include <iostream>
#include <iomanip>
struct Result{U anchor;unsigned dot;};
__host__ __device__ unsigned leftRotate(unsigned x,int n){return (x<<n)|(x>>(32-n));}
__host__ __device__ U accInput(unsigned id){return U(id)*0x1c69b3f74ac4ae35ull+0x287e30ba25f9cd45ull;}
__host__ __device__ unsigned initA(unsigned warp){return 0xc45dfe63u+warp*0x733cb71du;}
__host__ __device__ unsigned initB(unsigned warp){return 0xa2876dd9u+warp*0xa2539cabu;}
__device__ __forceinline__ void dotStep(unsigned a,unsigned b,unsigned(&d)[4]){
    unsigned a1=leftRotate(a,3),a2=leftRotate(a,7),a3=leftRotate(a,11),b1=leftRotate(b,5);
    asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc {%0,%1,%2,%3},"
        "{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]):"r"(a),"r"(a1),"r"(a2),"r"(a3),"r"(b),"r"(b1));
}
template<bool A,bool B> __global__ __launch_bounds__(128) void mixed(Result* dest,unsigned steps){
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x,warp=id>>5;
    U x=accInput(id),cross=accInput(id^913),anchor=0;
    unsigned a=initA(warp),b=initB(warp),d[4]{};
    #pragma unroll 1
    for(unsigned j=0;j<steps;j++){
        if constexpr(A){
            auto h=secondCoord<7>(x,cross);
            anchor+=U(SecondPhase<7,0,3>::tag(h))+SecondPhase<7,1,3>::tag(h)+SecondPhase<7,2,3>::tag(h);
            x+=0x9e3779b97f4a7c15ull;
        }
        if constexpr(B){dotStep(a,b,d);a+=0x53aa9f77;b+=0x8fd28491;}
    }
    if constexpr(A)dest[id].anchor=anchor;
    if constexpr(B)dest[id].dot=d[0]+d[1]+d[2]+d[3];
}
Result oracle(unsigned id,unsigned steps){
    U x=accInput(id),cross=accInput(id^913);unsigned a=initA(id>>5),b=initB(id>>5);Result result{};
    constexpr U top=~0ull<<57;
    for(unsigned j=0;j<steps;j++){
        U z=x*I2,y=z^(z>>27)^(z>>54);
        unsigned scalar=unsigned(((y&~(top|(top>>27)|(top>>54)))*I1)>>27);
        unsigned correction=unsigned(I2)*unsigned(cross>>57);
        unsigned d0=unsigned(y>>57)-correction,d1=unsigned(y>>30)-correction,d2=unsigned(y>>3)-correction;
        result.anchor+=U(unsigned(scalar*15289+((d0+3*d2)<<30)))+
            unsigned(scalar*304715+((3*d0)<<30))+unsigned(scalar*926883+((3*d0+d1+2*d2)<<30));
        unsigned b1=leftRotate(b,5);
        result.dot+=8*(std::popcount(a&b)+std::popcount(leftRotate(a,3)&b)+
                        std::popcount(leftRotate(a,7)&b1)+std::popcount(leftRotate(a,11)&b1));
        x+=G;a+=0x53aa9f77;b+=0x8fd28491;
    }
    return result;
}
int main(int argc,char**argv){
    if(argc!=3)return 2;unsigned steps=std::stoul(argv[1]),reps=std::stoul(argv[2]);int sm=0;
    CK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));
    int blocks=sm*8,threads=blocks*128;
    Result* d;CK(cudaMalloc(&d,threads*sizeof(Result)));
    cudaStream_t x,y;cudaEvent_t a,b,finish;
    CK(cudaStreamCreateWithFlags(&x,cudaStreamNonBlocking));CK(cudaStreamCreateWithFlags(&y,cudaStreamNonBlocking));
    CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));CK(cudaEventCreateWithFlags(&finish,cudaEventDisableTiming));
    auto launch=[&](int mode){
        CK(cudaEventRecord(a,x));CK(cudaStreamWaitEvent(y,a));
        if(mode==0||mode==2||mode==3)mixed<true,false><<<blocks,128,0,x>>>(d,steps);
        if(mode==1||mode==2||mode==3)mixed<false,true><<<blocks,128,0,(mode==3?y:x)>>>(d,steps);
        if(mode==4)mixed<true,true><<<blocks,128,0,x>>>(d,steps);
        if(mode==3){CK(cudaEventRecord(finish,y));CK(cudaStreamWaitEvent(x,finish));}
        CK(cudaEventRecord(b,x));CK(cudaEventSynchronize(b));float ms;CK(cudaEventElapsedTime(&ms,a,b));return ms;
    };
    launch(4);
    for(unsigned rep=0;rep<reps;rep++)for(int j=0;j<5;j++){
        int mode=(rep&1)?4-j:j;
        float ms=launch(mode);
        for(unsigned i:{0u,123u,unsigned(threads-1)}){
            Result h,o=oracle(i,steps);CK(cudaMemcpy(&h,d+i,sizeof(h),cudaMemcpyDeviceToHost));
            if((mode!=1&&h.anchor!=o.anchor)||(mode!=0&&h.dot!=o.dot)){std::cerr<<"CPU mismatch "<<mode<<' '<<i<<'\n';return 1;}
        }
        std::cout<<rep<<','<<mode<<','<<steps<<','<<threads<<','<<std::setprecision(9)<<ms<<'\n';
    }
    CK(cudaFree(d));CK(cudaStreamDestroy(x));CK(cudaStreamDestroy(y));
}
