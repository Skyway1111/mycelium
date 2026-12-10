#define main solver_cli
#include "solver.cu"
#undef main
template<class F> void describe(const char* name,F kernel,int block){
    cudaFuncAttributes a{}; int active=0;
    CK(cudaFuncGetAttributes(&a,kernel));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,block,0));
    printf("%s,%d,%d,%zu,%zu,%d,%d\n",name,block,a.numRegs,a.sharedSizeBytes,a.localSizeBytes,active,active*block/32);
}
int main(){
    cudaDeviceProp device; CK(cudaGetDeviceProperties(&device,0));
    fprintf(stderr,"%s, sm_%d%d, %d SMs, %d warps/SM\n",device.name,device.major,device.minor,device.multiProcessorCount,device.maxThreadsPerMultiProcessor/32);
    puts("method,threads,registers,smem_bytes,local_bytes,blocks_per_sm,warps_per_sm");
    #undef RESIDENT
    #define RESIDENT(name,B,M,UO,BL) describe(name,sparseFull<B,M,UO,BL,true>,BL);
    #undef SPARSE
    #define SPARSE(name,B,M,UO,BL) describe(name,sparse<B,M,UO,BL,true>,BL);
    #undef SQUARE
    #undef DIAG
    #define SQUARE(name,B,L,M,UO,BL) describe(name,square<B,L,M,UO,BL>,BL);
    #define DIAG(name,B,L,M,UO,BL) describe(name,diagonal<B,L,M,UO,BL>,BL);
    #include "squares.inc"
    #undef TILEGROUP
    #undef TILESTYLE
    #define TILESTYLE(name,R,C,M,N,E,B,G,S) describe(name,tiled<R,C,M,N,E,B,G,false,S>,B);
    #define TILEGROUP(name,R,C,M,N,E,B,G) TILESTYLE(name,R,C,M,N,E,B,G,0)
    #include "variants.inc"
    #undef STRIP
    #define STRIP(name,R,M,UO,O,B) describe(name,strip<R,M,UO,O,B>,B);
    #include "strips.inc"
}
