#define FUSED_LIBRARY
#include "fused_hunter.cu"

// The reference reaches farther along the west edge than along the north.
// Screen the actual geometry around both edges before paying for the lattice.
__device__ int largeDistance(U d,int dx,int dz,Target t){
    Raw r(d+salt(20));if(!gate(r,20))return 99;
    auto p=position(r,20);
    return boxDist(p.x-1+dx,p.y-1,p.z-1+dz,t);
}
__global__ void directed(U start,unsigned n,Hot*out,unsigned*counts,int threshold,int radius){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    U w=((start+i)<<4)|10;Target t=meta[0];
    auto ab=Coefficients::for_seed(w);U m=w^t.seed;
    U dw=(m-16*ab.a)^w,dn=(m-16*ab.b)^w,dnw=(m-16*ab.a-16*ab.b)^w;
    int west=largeDistance(dw,-16,0,t),north=largeDistance(dn,0,-16,t),nw=largeDistance(dnw,-16,-16,t);
    if(min(west,min(north,nw))>4)return;
    auto a=overlap(dw,-16,0,t),b=overlap(dn,0,-16,t),c=overlap(dnw,-16,-16,t);
    int weight=a.ore+b.ore+c.ore,large=(west<=3)+(north<=3)+(nw<=3),fos=a.fossil|b.fossil|c.fossil;
    if(weight<threshold && large<2 && !(fos && weight>=130))return;
    auto q=Query::prepare(ab,radius);auto pts=q.enumerate(m>>4,radius);
    for(auto p:pts){
        unsigned slot=atomicAdd(counts,1u);if(slot<capacity)out[slot]={t.seed,w,int(p.x),int(p.z),weight,large*2+fos};
    }
}
int main(int argc,char**argv){
    GpuLock gpu;
    if(argc!=6)return 2;
    std::ifstream in(argv[1]);Target t;i64 d;in>>d>>t.size>>t.faces>>t.x0>>t.y0>>t.z0>>t.x1>>t.y1>>t.z1;
    if(!in)return 2;t.seed=U(d);check(cudaMemcpyToSymbol(meta,&t,sizeof(t)));
    U start=number(argv[2]),count=number(argv[3]);int threshold=atoi(argv[4]),radius=atoi(argv[5]);
    if(start>modulus || count>modulus-start || radius<1 || radius>max_radius)return 2;
    Array<Hot> hot(capacity);Array<unsigned> used(1);std::vector<Hot>host(capacity);
    U hits=0;auto timer=Clock::now();
    for(U offset=0;offset<count;){
        unsigned n=std::min<U>(1<<26,count-offset),valid;
        check(cudaMemset(used.ptr,0,4));
        directed<<<(n+255)/256,256>>>(start+offset,n,hot.ptr,used.ptr,threshold,radius);
        check(cudaMemcpy(&valid,used.ptr,4,cudaMemcpyDeviceToHost));if(valid>capacity)return 1;
        if(valid){check(cudaMemcpy(host.data(),hot.ptr,valid*sizeof(Hot),cudaMemcpyDeviceToHost));
            for(unsigned j=0;j<valid;j++){auto h=host[j];
                if(Coefficients::for_seed(h.world).forward(h.world,h.x,h.z)!=h.seed)throw std::runtime_error("forward mismatch");
                printf("%ld\t%ld\t%d\t%d\t%d\t%d\n",i64(h.seed),i64(h.world),h.x,h.z,h.weight,h.fossil);
            }
        }
        hits+=valid;offset+=n;
    }
    fprintf(stderr,"start=%lu worlds=%lu threshold=%d radius=%d hotRealizations=%lu seconds=%.3f\n",start,count,threshold,radius,hits,seconds(timer));
}
