#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
using U=unsigned long long;
#define CK(call) do{cudaError_t e=(call);if(e!=cudaSuccess){fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e));exit(2);}}while(0)
struct Row{U l,h;unsigned rhs;};
__constant__ Row table[64];
__device__ __forceinline__ U mix(U u){
    U y=(u^(u>>30))*0xbf58476d1ce4e5b9ULL;
    return (y^(y>>27))*0x94d049bb133111ebULL;
}
__device__ __forceinline__ unsigned wrong(U l,U h,int j){
    Row row=table[j];
    return (__popcll((l&row.l)^(h&row.h))^row.rhs)&1;
}
template<int first> __global__ void scan(U start,U count,U* output){
    for(U i=U(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=U(gridDim.x)*blockDim.x){
        U u=start+i,l=mix(u),h=mix(u+0x9e3779b97f4a7c15ULL);
        unsigned fail=0;
        #pragma unroll
        for(int j=0;j<first;j++)fail|=wrong(l,h,j);
        if(fail)continue;
        bool ok=true;
        for(int j=first;j<64;j++)if(wrong(l,h,j)){ok=false;break;}
        if(ok){U ix=atomicAdd(output,1ULL);if(ix<31)output[1+ix]=u;}
    }
}
int main(int argc,char**argv){
    int bits=atoi(argv[1]),first=atoi(argv[2]),rep=atoi(argv[3]);
    Row input[64];U plant;
    if(scanf("%llu",&plant)!=1)return 2;
    for(auto& r:input)if(scanf("%llu%llu%u",&r.l,&r.h,&r.rhs)!=3)return 2;
    CK(cudaMemcpyToSymbol(table,input,sizeof(input)));
    U count=1ULL<<bits,start=plant&~(count-1),*output;
    CK(cudaMalloc(&output,32*sizeof(U)));
    cudaDeviceProp prop;CK(cudaGetDeviceProperties(&prop,0));
    int blocks=prop.multiProcessorCount*16;
    cudaEvent_t begin,end;CK(cudaEventCreate(&begin));CK(cudaEventCreate(&end));
    printf("{\"gpu\":\"%s\",\"bits\":%d,\"first\":%d,\"start\":%llu,\"ms\":[",prop.name,bits,first,start);
    for(int i=-1;i<rep;i++){
        CK(cudaMemset(output,0,sizeof(U)*32));CK(cudaEventRecord(begin));
        if(first==0)scan<0><<<blocks,256>>>(start,count,output);
        else if(first==4)scan<4><<<blocks,256>>>(start,count,output);
        else if(first==8)scan<8><<<blocks,256>>>(start,count,output);
        else return 2;
        CK(cudaGetLastError());CK(cudaEventRecord(end));CK(cudaEventSynchronize(end));
        float ms;CK(cudaEventElapsedTime(&ms,begin,end));
        if(i>=0)printf("%s%.6f",i?",":"",ms);
    }
    U ans[32];CK(cudaMemcpy(ans,output,sizeof(ans),cudaMemcpyDeviceToHost));
    if(ans[0]>31)return 4;
    printf("],\"solutions\":[");for(U i=1;i<=ans[0];i++)printf("%s%llu",i==1?"":",",ans[i]);puts("]}");
    CK(cudaFree(output));
}
