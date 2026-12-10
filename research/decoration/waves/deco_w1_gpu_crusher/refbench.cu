#define main upstream_main
#include "../../ref/decorationreverse.cu"
#undef main
#include <algorithm>
// Same kernel and launch geometry as upstream. For bounded correctness checks
// the final grid can be smaller; round the final block and discard its padding.
int main(int argc, char** argv) {
    if (argc != 6) return 2;
    uint64_t dec = strtoull(argv[1], nullptr, 0);
    uint64_t x = strtoll(argv[2], nullptr, 0) * uint64_t(16);
    uint64_t z = strtoll(argv[3], nullptr, 0) * uint64_t(16);
    uint64_t begin = strtoull(argv[4], nullptr, 0);
    uint64_t n = strtoull(argv[5], nullptr, 0);
    if (!n || begin >= (1ull << 59) || n > (1ull << 59) - begin) return 2;
    if(getenv("DECO_KERNEL_INFO")) {
        cudaFuncAttributes a; CUDA_CHECK(cudaFuncGetAttributes(&a,searchKernel));
        int active; CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,searchKernel,THREAD_SIZE,0));
        fprintf(stderr,"runtime_sass_sm=%d embedded_ptx_sm=%d regs=%d local=%zu smem=%zu blocks_per_sm=%d threads=%llu\n",
                a.binaryVersion,a.ptxVersion,a.numRegs,a.localSizeBytes,a.sharedSizeBytes,active,THREAD_SIZE);
    }
    int *cnt; Result *dev;
    CUDA_CHECK(cudaMalloc(&cnt,sizeof(int)));
    // No upstream bounds check. Restrict this harness to the documented sparse tests.
    CUDA_CHECK(cudaMalloc(&dev,1024*sizeof(Result)));
    cudaEvent_t a,b; CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b));
    auto launch = [&](uint64_t p, uint64_t size) {
        searchKernel<<<(size + THREAD_SIZE-1)/THREAD_SIZE,THREAD_SIZE>>>(
            p, dev, cnt, nullptr, dec, x, z);
        CUDA_CHECK(cudaGetLastError());
    };
    CUDA_CHECK(cudaMemset(cnt,0,sizeof(int)));
    launch(begin,std::min(n,uint64_t(1)<<23));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemset(cnt,0,sizeof(int)));
    CUDA_CHECK(cudaEventRecord(a));
    for (uint64_t i=0;i<n;i+=BATCH_SIZE) launch(begin+i,std::min(uint64_t(BATCH_SIZE),n-i));
    CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b));
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));
    int count; CUDA_CHECK(cudaMemcpy(&count,cnt,sizeof(int),cudaMemcpyDeviceToHost));
    if(count<0 || count>1024) return 3;
    std::vector<Result> out(count);
    if(count) CUDA_CHECK(cudaMemcpy(out.data(),dev,count*sizeof(Result),cudaMemcpyDeviceToHost));
    for(auto r:out) if((r.seed>>5)-begin<n) printf("seed %llu\n",(unsigned long long)r.seed);
    printf("ms %.6f\n",ms);
}
