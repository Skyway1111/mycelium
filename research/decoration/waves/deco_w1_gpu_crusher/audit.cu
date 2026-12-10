#define main solver_main
#include "solver.cu"
#undef main
#include <cstring>
#include <iostream>
#include <vector>
#include <chrono>
#include <inttypes.h>
namespace original {
#define main upstream_main
#include "../../ref/decorationreverse.cu"
#undef main
}
template<int Mode>
__global__ void allPlants(Params p, U base,unsigned* errors) {
    U index=U(blockIdx.x)*blockDim.x+threadIdx.x;
    // An odd multiplier walks a dispersed set of unique 64-bit seeds.
    U w=base+index*G,u=w^X;
    int64_t a,b;
    original::compute_ab(u,a,b);
    U dec=(U(a)*U(int64_t(int32_t(p.x)))*16+U(b)*U(int64_t(int32_t(p.z)))*16)^w;
    W target=W((w^dec)>>(p.f-1));
    bool pass=test<Mode>(first(u),first(u+G),target,131071,p);
    U residue=(dec^((U(p.x)+p.z)<<4))&mask(p.f);
    if(!pass || residue!=(w&mask(p.f)) || forward(w,p)!=dec) atomicAdd(errors,1);
}
template<int Mode> void check(int x,int z,const char* mode,unsigned bits) {
    Params p=params(0,x,z); configure(p,mode);
    unsigned* dev; CK(cudaMalloc(&dev,sizeof(unsigned))); CK(cudaMemset(dev,0,sizeof(unsigned)));
    allPlants<Mode><<<(1u<<bits)/256,256>>>(p,0x371f2849ef2bcb36ull,dev);
    unsigned n; CK(cudaMemcpy(&n,dev,sizeof(n),cudaMemcpyDeviceToHost)); CK(cudaFree(dev));
    printf("%s,%d,%d,%u,%u\n",mode,x,z,1u<<bits,n);
    if(n) throw std::runtime_error("forward or filter mismatch");
}
__global__ void refAll(U firstPrefix,Params p,Output* out) {
    U w=((firstPrefix+U(blockDim.x)*blockIdx.x+threadIdx.x)<<p.f)|p.residue;
    int64_t a,b;
    original::compute_ab(w^X,a,b);
    if(((U(a)*U(int64_t(int32_t(p.x)))*16+U(b)*U(int64_t(int32_t(p.z)))*16)^w)==p.dec) {
        auto index=atomicAdd(&out->count,1ull);
        if(index<32) out->hits[index]=w;
    }
}
int main(int argc,char**argv) try {
    if(argc==4) {
        Params p=params(number(argv[1]),int64_t(number(argv[2])),int64_t(number(argv[3])));
        if(p.f!=25) throw std::runtime_error("full-domain audit expects 25 fixed bits");
        Output *dev,out; CK(cudaMalloc(&dev,sizeof(out))); CK(cudaMemset(dev,0,sizeof(out)));
        for(U i=0;i<(1ull<<39);i+=(1ull<<32)) refAll<<<1u<<24,256>>>(i,p,dev);
        CK(cudaMemcpy(&out,dev,sizeof(out),cudaMemcpyDeviceToHost));
        if(out.count>32) throw std::runtime_error("audit output overflow");
        for(unsigned i=0;i<out.count;i++) printf("seed %llu\n",(unsigned long long)out.hits[i]);
        return 0;
    }

    cudaDeviceProp gpu; CK(cudaGetDeviceProperties(&gpu,0));
    auto winner=tiled<256,16,13,2,2,256,32>;
    cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a,winner));
    int active; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,winner,256,0));
    fprintf(stderr,"gpu=%s sms=%d max_warps_per_sm=%d regs=%d local=%zu smem=%zu blocks_per_sm=%d block=256\n",
            gpu.name,gpu.multiProcessorCount,gpu.maxThreadsPerMultiProcessor/32,a.numRegs,a.localSizeBytes,a.sharedSizeBytes,active);
    puts("method,x,z,independent_forward_targets,errors");
    check<13>(5,7,"compact",28);
    check<11>(5,7,"mask512",28);
    check<13>(-135789,51233,"compact",28);
    check<19>(-512,1024,"foldSmall",28);
    check<22>(-11,512,"axwide",28);
    check<23>(1024,-5,"azwide",28);
    check<22>(-3,0,"axwide",28);
    check<23>(0,11,"azwide",28);
    return 0;
} catch(const std::exception& e) { fprintf(stderr,"%s\n",e.what()); return 1; }
