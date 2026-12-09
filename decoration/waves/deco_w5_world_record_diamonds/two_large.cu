#include "gpu_lock.hpp"
#define FUSED_LIBRARY
#include "fused_hunter.cu"
#include "near_lut.cuh"

template<int dx,int dz> __device__ bool fossilTouches(U d){
    Raw r(d+salt(1));if(!gate(r,1))return false;
    auto p=position(r,1);int rot=bounded(r,4),idx=bounded(r,8);
    constexpr int xs[]={3,5,7,9,6,7,5,4},zs[]={13,13,13,13,7,5,5,4};
    int rx=(rot%2?zs[idx]:xs[idx])/2,rz=(rot%2?xs[idx]:zs[idx])/2;
    int base=max(-54,p.y-15-bounded(r,10));
    return p.x+dx+rx>=-2 && p.x+dx-rx<=7 && p.z+dz+rz>=-3 && p.z+dz-rz<=10 && base<=-41 && base+7>=-53;
}
template<int dx,int dz> __device__ bool touches(U d,bool secondary){
    Raw r(d+salt(20));if(!gate(r,20))return false;
    int x=bounded(r,16)+dx,z=bounded(r,16)+dz;
    if(x < -5 || x>11 || z < -6 || z>(secondary?11:14))return false;
    int y=-144+bounded(r,81);y+=bounded(r,81);
    return secondary?(y>=-59 && y<=-39):(y>=-56 && y<=-36);
}
__global__ void pairsOnly(U start,unsigned n,U d,U*out,unsigned*used,const unsigned*spans,const short*zs,nearby::Hit*nearOut,int nearRadius,bool withFossil){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    bool secondary=(d&15)==2;U world=((start+i)<<4)|(d&15), m=d^world;
    auto ab=Coefficients::for_seed(world);
    if(spans)nearby::checkNear(world,m>>4,ab,nearRadius,spans,zs,nearOut,used+2);
    bool w=touches<-16,0>((m-16*ab.a)^world,secondary);
    bool nside=touches<0,-16>((m-16*ab.b)^world,secondary);
    if(!(w || nside))return;
    if(!(w && nside) && !touches<-16,-16>((m-16*ab.a-16*ab.b)^world,secondary)){
        if(!withFossil)return;
        if(!fossilTouches<-16,0>((m-16*ab.a)^world) && !fossilTouches<0,-16>((m-16*ab.b)^world)
           && !fossilTouches<-16,-16>((m-16*ab.a-16*ab.b)^world))return;
        atomicAdd(used+3,1u);
    }
    unsigned slot=atomicAdd(used,1u);if(slot<capacity)out[slot]=world;
}
__global__ void locate(const U* world,const unsigned*used,U d,Hot*out,unsigned*hits,int radius){
    for(unsigned j=blockIdx.x*blockDim.x+threadIdx.x;j<*used && j<capacity;j+=blockDim.x*gridDim.x){
        U w=world[j];auto ab=Coefficients::for_seed(w);auto q=Query::prepare(ab,radius);
        for(auto p:q.enumerate((w^d)>>4,radius)){
            unsigned slot=atomicAdd(hits,1u);if(slot<capacity)out[slot]={d,w,int(p.x),int(p.z),0,0};
        }
    }
}
int main(int argc,char**argv){
    GpuLock gpu;
    if(argc<3 || argc>5)return 2;
    U start=number(argv[1]),count=number(argv[2]),d=argc>=4?number(argv[3],true):U(-6891848762888992262LL);
    if(start>modulus || count>modulus-start)return 2;
    std::string mode=argc==5?argv[4]:(argc==3?"mixedR128":"mixed");
    if(mode!="large" && mode!="largeR256" && mode!="mixedR128" && mode!="mixed")return 2;
    int nearRadius=mode=="largeR256"?256:mode=="mixedR128"?128:0;
    bool withFossil=mode=="mixed" || mode=="mixedR128";
    Array<U> raw(capacity);Array<Hot> hot(capacity);auto lut=nearRadius?nearby::build(nearRadius):nearby::Lut{{0},{0}};Array<unsigned> spans(lut.spans.size());Array<short> zs(lut.zs.size());
    check(cudaMemcpy(spans.ptr,lut.spans.data(),lut.spans.size()*4,cudaMemcpyHostToDevice));
    check(cudaMemcpy(zs.ptr,lut.zs.data(),lut.zs.size()*2,cudaMemcpyHostToDevice));
    Array<nearby::Hit> nearOut(4096);std::vector<nearby::Hit> nearHost(4096);
    Array<unsigned> used(4);std::vector<Hot>host(capacity);
    U hits=0,qual=0,near=0,fossil=0;auto timer=Clock::now();
    for(U offset=0;offset<count;){
        unsigned n=std::min<U>(1<<28,count-offset),c[4];
        check(cudaMemset(used.ptr,0,16));
        pairsOnly<<<(n+255)/256,256>>>(start+offset,n,d,raw.ptr,used.ptr,nearRadius?spans.ptr:nullptr,zs.ptr,nearOut.ptr,nearRadius,withFossil);
        locate<<<64,128>>>(raw.ptr,used.ptr,d,hot.ptr,used.ptr+1,1874998);
        check(cudaMemcpy(c,used.ptr,16,cudaMemcpyDeviceToHost));if(c[0]>capacity || c[1]>capacity || c[2]>4096)return 1;
        if(c[1]){check(cudaMemcpy(host.data(),hot.ptr,c[1]*sizeof(Hot),cudaMemcpyDeviceToHost));for(unsigned j=0;j<c[1];j++){
            auto h=host[j];if(Coefficients::for_seed(h.world).forward(h.world,h.x,h.z)!=d)throw std::runtime_error("forward mismatch");
            printf("%ld %ld %d %d\n",i64(d),i64(h.world),h.x,h.z);
        }}
        if(c[2]){check(cudaMemcpy(nearHost.data(),nearOut.ptr,c[2]*sizeof(nearby::Hit),cudaMemcpyDeviceToHost));
            for(unsigned j=0;j<c[2];j++){auto h=nearHost[j];if(Coefficients::for_seed(h.w).forward(h.w,h.x,h.z)!=d)return 1;
                printf("%ld %ld %d %d\n",i64(d),i64(h.w),h.x,h.z);
            }
        }
        fossil+=c[3];near+=c[2];hits+=c[1];qual+=c[0];offset+=n;
    }
    fprintf(stderr,"mode=%s target=%ld start=%lu worlds=%lu twoLargeWorlds=%lu fossilOnlyWorlds=%lu hotRealizations=%lu nearHits=%lu seconds=%.3f\n",mode.c_str(),i64(d),start,count,qual-fossil,fossil,hits,near,seconds(timer));
}
