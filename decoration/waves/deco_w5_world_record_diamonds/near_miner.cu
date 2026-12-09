#include "gpu_lock.hpp"
// Enumerate actual near-origin world/chunk pairs. Test a second large placement
// on the other side of an edge before replaying the more numerous buried attempts.
#include "../deco_w4_mega_diamond_vein/rng.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
struct Hit{U d,w;int x,z;};
constexpr unsigned cap=65536;
__device__ int dist(Pos a,Pos b){return max(max(abs(a.x-b.x),abs(a.y-b.y)),abs(a.z-b.z));}
__device__ int weight(U d,int dx,int dz,Pos p){
    int value=0;p.x-=dx;p.z-=dz;
    Raw buried(d+salt(21)),med(d+salt(19)),small(d+salt(18));
    for(int i=0;i<4;i++){
        int v=dist(p,position(buried,21));value+=max(0,7-v)*8;
        if(i<3){buried.next();bounded(buried,3);bounded(buried,3);
            #pragma unroll
            for(int j=0;j<16;j++)buried.next();
        }
    }
    value+=max(0,7-dist(p,position(med,19)))*8+max(0,7-dist(p,position(small,18)))*3;
    return value;
}
__device__ int otherLarge(U d,int dx,int dz,Pos p){
    Raw r(d+salt(20));if(!gate(r,20))return 99;
    Pos q=position(r,20);q.x+=dx;q.z+=dz;return dist(p,q);
}
__global__ void originMine(U start,unsigned n,Hit*out,unsigned*used,int cutoff,bool extend){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    U w=(start+i)*0xe3779b97f4a7c150ULL+10;
    Raw l(w+salt(20));if(!gate(l,20))return;Pos p=position(l,20);
    if(p.y < -59 || p.y > -17 || min(min(p.x,15-p.x),min(p.z,15-p.z))>4)return;
    Raw wr(w);U a=wr.odd(),b=wr.odd();
    int dx=p.x<8?-16:16,dz=p.z<8?-16:16;
    U ew=(U(dx)*a)^w,ns=(U(dz)*b)^w,di=(U(dx)*a+U(dz)*b)^w;
    int ex=otherLarge(ew,dx,0,p),nz=otherLarge(ns,0,dz,p),dd=otherLarge(di,dx,dz,p);
    int best=min(ex,min(nz,dd));
    bool triple=extend && (ex<=6)+(nz<=6)+(dd<=6)>=2,quad=extend && ex<=10 && nz<=10 && dd<=10;
    if(best>5 && !triple && !quad)return;
    int total=weight(w,0,0,p)+weight(ew,dx,0,p)+weight(ns,0,dz,p)+weight(di,dx,dz,p);
    total+=15*(max(0,7-ex)+max(0,7-nz)+max(0,7-dd));
    if(total<cutoff && !triple && !quad)return;
    unsigned j=atomicAdd(used,1u);if(j<cap)out[j]={w,w,0,0};
}
__global__ void nearMine(U start,unsigned n,Hit*out,unsigned*used,int cutoff){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    U index=start+i,w=index*0xe3779b97f4a7c150ULL+10;
    // One sampled writer per world in an R32 square.
    int cx=int((index>>20)&63)-32,cz=int((index>>26)&63)-32;
    Raw wr(w);U a=wr.odd(),b=wr.odd(),m=16*(U(cx)*a+U(cz)*b),d=m^w;
    Raw l(d+salt(20));if(!gate(l,20))return;
    Pos p=position(l,20);if(p.x>4 || p.y< -58 || p.y> -26)return;
    U west=(m-16*a)^w;Raw l2(west+salt(20));if(!gate(l2,20))return;
    Pos q=position(l2,20);q.x-=16;
    if(dist(p,q)>5)return;
    Pos mid{(p.x+q.x)/2,(p.y+q.y)/2,(p.z+q.z)/2};
    int s=weight(d,0,0,mid)+weight(west,-16,0,mid);
    if(mid.z<=5){s+=weight((m-16*b)^w,0,-16,mid)+weight((m-16*a-16*b)^w,-16,-16,mid);}
    if(mid.z>=10){s+=weight((m+16*b)^w,0,16,mid)+weight((m-16*a+16*b)^w,-16,16,mid);}
    if(s<cutoff)return;
    unsigned j=atomicAdd(used,1u);if(j<cap)out[j]={d,w,cx,cz};
}
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(int argc,char**argv){
    GpuLock gpu;
    if(argc!=4 && argc!=5)return 2;
    U start=strtoull(argv[1],nullptr,10),count=strtoull(argv[2],nullptr,10);int cutoff=atoi(argv[3]);
    Hit*out;unsigned*used;check(cudaMalloc(&out,cap*sizeof(Hit)));check(cudaMalloc(&used,4));Hit*host=new Hit[cap];U total=0;
    auto t=std::chrono::steady_clock::now();
    for(U base=0;base<count;){unsigned n=std::min<U>(1<<28,count-base),valid;
        check(cudaMemset(used,0,4));
        if(argc==5)originMine<<<(n+255)/256,256>>>(start+base,n,out,used,cutoff,std::string_view(argv[4])=="origin");
        else nearMine<<<(n+255)/256,256>>>(start+base,n,out,used,cutoff);
        check(cudaMemcpy(&valid,used,4,cudaMemcpyDeviceToHost));if(valid>cap)return 1;
        if(valid){check(cudaMemcpy(host,out,sizeof(Hit)*valid,cudaMemcpyDeviceToHost));for(unsigned j=0;j<valid;j++)
            printf("%ld %ld %d %d\n",int64_t(host[j].d),int64_t(host[j].w),host[j].x,host[j].z);}
        total+=valid;base+=n;
    }
    fprintf(stderr,"start=%lu worlds=%lu cutoff=%d hot=%lu seconds=%.3f\n",start,count,cutoff,total,std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count());
}
