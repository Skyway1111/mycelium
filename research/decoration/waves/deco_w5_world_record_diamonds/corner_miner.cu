#include "gpu_lock.hpp"
#include "../deco_w4_mega_diamond_vein/rng.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
constexpr unsigned capacity=1<<18;
__device__ int distance(Pos p, Pos q){return max(abs(p.x-q.x),max(abs(p.y-q.y),abs(p.z-q.z)));}
__global__ void mine(U start,unsigned n,U* hits,unsigned* used){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    U d=10+(start+i)*0xe3779b97f4a7c150ULL;
    Raw large(d+salt(20));if(!gate(large,20))return;
    Pos p=position(large,20);if(p.x>6 || p.z>6 || p.y< -57 || p.y> -39)return;
    Raw r(d+salt(21));int buried=0, tight=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int dist=distance(position(r,21),p);
        buried+=dist<=6;tight+=dist<=4;
        if(j<3){
            r.next();bounded(r,3);bounded(r,3);
            #pragma unroll
            for(int k=0;k<16;k++)r.next();
        }
    }
    if(buried<2)return;
    Raw med(d+salt(19));
    if(!(buried>=3 || (tight>=1 && distance(position(med,19),p)<=5)))return;
    unsigned slot=atomicAdd(used,1u);if(slot<capacity)hits[slot]=d;
}
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(int argc,char**argv){
    GpuLock gpu;
    if(argc!=3)return 2;
    U start=strtoull(argv[1],nullptr,10),count=strtoull(argv[2],nullptr,10);
    U*out;unsigned*used;check(cudaMalloc(&out,8*capacity));check(cudaMalloc(&used,4));
    U*host=new U[capacity];U total=0;
    auto t=std::chrono::steady_clock::now();
    for(U base=0;base<count;){
        unsigned n=std::min<U>(1<<27,count-base),valid;
        check(cudaMemset(used,0,4));mine<<<(n+255)/256,256>>>(start+base,n,out,used);
        check(cudaMemcpy(&valid,used,4,cudaMemcpyDeviceToHost));
        if(valid>capacity)throw std::runtime_error("output overflow");
        check(cudaMemcpy(host,out,8*valid,cudaMemcpyDeviceToHost));
        if(fwrite(host,8,valid,stdout)!=valid)return 1;
        total+=valid;base+=n;
    }
    fprintf(stderr,"start=%lu seeds=%lu candidates=%lu seconds=%.3f\n",start,count,total,std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count());
}
