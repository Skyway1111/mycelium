// Screen neighbor feature rolls before paying for lattice reduction. Coordinates are relative to the target writer.
#include "../deco_w1_free_chunk_lattice/lattice.hpp"
#include "../deco_w4_mega_diamond_vein/rng.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
using lattice::Coefficients;
struct Box {int x0,y0,z0,x1,y1,z1;};
struct Hit {U world;int x,z;};
constexpr unsigned capacity=1u<<20;
__device__ bool touches(U d,int dx,int dz,Box box,int id){
    Raw r(d+salt(id));if(!gate(r,id))return false;
    auto p=position(r,id);p.x+=dx;p.z+=dz;
    return p.x>=box.x0-2 && p.x<=box.x1+3 && p.z>=box.z0-2 && p.z<=box.z1+3 &&
           p.y>=box.y0-1 && p.y<=box.y1+5;
}
__global__ void neighbors(U high,unsigned n,U d,Box box,int sx,int sz,bool single,U* out,unsigned* used){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    U w=((high+i)<<4)|(d&15),m=w^d;auto ab=Coefficients::for_seed(w);
    U x=m+16*sx*ab.a,z=m+16*sz*ab.b,diagonal=x+16*sz*ab.b;
    bool west=touches(x^w,16*sx,0,box,20),north=touches(z^w,0,16*sz,box,20);
    if(!(west||north))return;
    if(!single && !(west&&north) && !touches(diagonal^w,16*sx,16*sz,box,20) &&
       !touches((west?z:x)^w,west?0:16*sx,west?16*sz:0,box,19) &&
       !touches((west?x:z)^w,west?16*sx:0,west?0:16*sz,box,19) &&
       !touches((west?x:z)^w,west?16*sx:0,west?0:16*sz,box,21))return;
    unsigned j=atomicAdd(used,1);if(j<capacity)out[j]=w;
}
__global__ void locate(U d,const U* worlds,unsigned* used,Hit* hits){
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<min(*used,capacity);i+=gridDim.x*blockDim.x){
        U w=worlds[i];auto ab=Coefficients::for_seed(w);auto q=lattice::Query::prepare(ab,1874997);
        for(auto p:q.enumerate((w^d)>>4,1874997)){
            unsigned j=atomicAdd(used+1,1);if(j<capacity)hits[j]={w,int(p.x),int(p.z)};
        }
    }
}
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(int argc,char**argv){
    if(argc!=11)return 2;
    bool single=std::string(argv[10])=="single";
    if(!single && std::string(argv[10])!="stacked")return 2;
    U d=strtoull(argv[1],nullptr,0),start=strtoull(argv[2],nullptr,0),count=strtoull(argv[3],nullptr,0);
    if(start>lattice::modulus || count>lattice::modulus-start)return 2;
    Box b{atoi(argv[4]),atoi(argv[5]),atoi(argv[6]),atoi(argv[7]),atoi(argv[8]),atoi(argv[9])};
    int sx=b.x0+b.x1<15?-1:1,sz=b.z0+b.z1<15?-1:1;
    U* worlds;Hit* hits;unsigned* used;check(cudaMalloc(&worlds,8*capacity));check(cudaMalloc(&hits,sizeof(Hit)*capacity));check(cudaMalloc(&used,8));
    std::vector<Hit> host(capacity);U qualified=0,realized=0;auto t=std::chrono::steady_clock::now();
    for(U offset=0;offset<count;){
        unsigned n=std::min<U>(1<<25,count-offset),c[2];check(cudaMemset(used,0,8));
        neighbors<<<(n+255)/256,256>>>(start+offset,n,d,b,sx,sz,single,worlds,used);
        locate<<<128,128>>>(d,worlds,used,hits);
        check(cudaMemcpy(c,used,8,cudaMemcpyDeviceToHost));if(c[0]>capacity || c[1]>capacity)throw std::runtime_error("overflow");
        if(c[1]){check(cudaMemcpy(host.data(),hits,sizeof(Hit)*c[1],cudaMemcpyDeviceToHost));
            for(unsigned j=0;j<c[1];j++){auto h=host[j];if(Coefficients::for_seed(h.world).forward(h.world,h.x,h.z)!=d)abort();
                printf("%ld\t%ld\t%d\t%d\n",int64_t(d),int64_t(h.world),h.x,h.z);}}
        qualified+=c[0];realized+=c[1];offset+=n;
    }
    double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    fprintf(stderr,"decoration=%ld start=%lu worlds=%lu qualified=%lu realizations=%lu seconds=%.6f billion_per_second=%.6f\n",int64_t(d),start,count,qualified,realized,elapsed,count/elapsed/1e9);
}
