#include "../deco_w1_free_chunk_lattice/lattice.hpp"
#include "gpu_lock.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
using namespace lattice;
#include "near_lut.cuh"
using nearby::Hit;
__global__ void search(u64 first,unsigned n,u64 d,int radius,const unsigned*spans,const short*zs,nearby::Hit*out,unsigned*used){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    u64 w=((first+i)<<4)|(d&15);
    nearby::checkNear(w,(w^d)>>4,Coefficients::for_seed(w),radius,spans,zs,out,used);
}
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>T* upload(const std::vector<T>&v){
    T*p;check(cudaMalloc(&p,v.size()*sizeof(T)));check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;
}
int main(int argc,char**argv){
    if(argc!=5)return 2;
    u64 d=strtoll(argv[1],nullptr,10),first=strtoull(argv[2],nullptr,10),total=strtoull(argv[3],nullptr,10);
    int radius=atoi(argv[4]);if(radius<1 || radius>512 || first>modulus || total>modulus-first)return 2;
    auto lut=nearby::build(radius);GpuLock gpu;auto spans=upload(lut.spans);auto zs=upload(lut.zs);
    unsigned*used;Hit*out;check(cudaMalloc(&used,4));check(cudaMalloc(&out,4096*sizeof(Hit)));Hit host[4096];
    u64 hits=0;auto timer=std::chrono::steady_clock::now();
    for(u64 sofar=0;sofar<total;){
        unsigned n=std::min<u64>(1<<27,total-sofar),valid;
        check(cudaMemset(used,0,4));
        search<<<(n+255)/256,256>>>(first+sofar,n,d,radius,spans,zs,out,used);
        check(cudaMemcpy(&valid,used,4,cudaMemcpyDeviceToHost));if(valid>4096)return 1;
        if(valid){
            check(cudaMemcpy(host,out,valid*sizeof(Hit),cudaMemcpyDeviceToHost));
            for(unsigned i=0;i<valid;i++){auto h=host[i];
                if(Coefficients::for_seed(h.w).forward(h.w,h.x,h.z)!=d)throw std::runtime_error("forward mismatch");
                printf("%ld %ld %d %d\n",i64(d),i64(h.w),h.x,h.z);
            }
        }
        hits+=valid;sofar+=n;
    }
    fprintf(stderr,"target=%ld start=%lu worlds=%lu radius=%d realizations=%lu seconds=%.3f\n",i64(d),first,total,radius,hits,std::chrono::duration<double>(std::chrono::steady_clock::now()-timer).count());
}
