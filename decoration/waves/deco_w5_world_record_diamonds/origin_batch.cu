#define FUSED_LIBRARY
#include "fused_hunter.cu"
__global__ void originBatch(const U* seeds,unsigned n,U* out,unsigned*used){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    U w=seeds[i];auto ab=Coefficients::for_seed(w);
    Raw l(w+salt(20));if(!gate(l,20))return;Pos p=position(l,20);
    Target t{w,0,0,p.x-3,p.y-5,p.z-3,p.x+2,p.y+1,p.z+2};
    auto a=overlap((-16*ab.a)^w,-16,0,t),b=overlap((-16*ab.b)^w,0,-16,t);
    auto c=overlap((-16*ab.a-16*ab.b)^w,-16,-16,t);
    if(a.ore+b.ore+c.ore>=35 || a.fossil || b.fossil || c.fossil)out[atomicAdd(used,1u)]=w;
}
int main(){
    GpuLock gpu;
    constexpr unsigned batch=1<<20;Array<U> seeds(batch),out(batch);Array<unsigned> used(1);std::vector<U> host(batch);U total=0,hits=0;
    for(;;){
        unsigned n=fread(host.data(),8,batch,stdin);if(!n)break;
        check(cudaMemcpy(seeds.ptr,host.data(),n*8,cudaMemcpyHostToDevice));check(cudaMemset(used.ptr,0,4));
        originBatch<<<(n+255)/256,256>>>(seeds.ptr,n,out.ptr,used.ptr);unsigned valid;
        check(cudaMemcpy(&valid,used.ptr,4,cudaMemcpyDeviceToHost));check(cudaMemcpy(host.data(),out.ptr,valid*8,cudaMemcpyDeviceToHost));
        for(unsigned j=0;j<valid;j++)printf("%ld %ld 0 0\n",i64(host[j]),i64(host[j]));
        total+=n;hits+=valid;
    }
    fprintf(stderr,"originRealizations=%lu retained=%lu\n",total,hits);
}
