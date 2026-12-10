#include "rng.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <stdexcept>
#include <fstream>
#include <sstream>
#include <vector>

void cudaCheck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
HD int distance(Pos a,Pos b){return max(max(abs(a.x-b.x),abs(a.z-b.z)),abs(a.y-b.y));}
__device__ int nearBuried(U d,Pos large){
    Raw r(d+salt(21));int hits=0;
    for(int i=0;i<4;i++){
        Pos p=position(r,21);hits+=distance(p,large)<=4;
        if(i<3){
            r.next();bounded(r,3);bounded(r,3);
            #pragma unroll
            for(int j=0;j<16;j++)r.next();
        }
    }
    return hits;
}
constexpr unsigned capacity=1<<20;
template<bool nearSpawn> __global__ void mine(U start,unsigned count,U*out,unsigned* used){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    U d=(start+i)*0xe3779b97f4a7c150ULL;
    if(nearSpawn){
        U loc=start+i,w=(loc>>8)<<4;int x=int(loc&15)-8,z=int((loc>>4)&15)-8;
        if(!x && !z)return;
        Raw wr(w);U a=wr.odd(),b=wr.odd();d=w^(16*(U(x)*a+U(z)*b));
    }
    Raw largeR(d+salt(20));if(!gate(largeR,20))return;
    Pos p=position(largeR,20);if(p.y< -59 || p.y>4)return;
    Raw medR(d+salt(19)),smallR(d+salt(18));
    int med=distance(p,position(medR,19))<=4,small=distance(p,position(smallR,18))<=4;
    bool corner=p.x>=12 && p.z>=12;
    Raw fos(d+salt(1));bool fossilHit=false;
    if(gate(fos,1)){
        Pos f=position(fos,1);int rot=bounded(fos,4),idx=bounded(fos,8),bury=bounded(fos,10);
        const int xs[8]={3,5,7,9,6,7,5,4},zs[8]={13,13,13,13,7,5,5,4};
        int dx=(rot%2?zs[idx]:xs[idx])/2,dz=(rot%2?xs[idx]:zs[idx])/2;
        int base=max(-54,f.y-15-bury);
        fossilHit=abs(f.x-p.x)<=dx+1 && abs(f.z-p.z)<=dz+1 && p.y>=base-1 && p.y<=base+6;
    }
    // A single buried hit is sufficient at the southeast corner. Two buried
    // hits elsewhere are also interesting without an initial medium/small hit.
    int buried=nearBuried(d,p);
    if(!(fossilHit || buried+med+small>=2 || (corner && buried+med+small>=1)))return;
    unsigned slot=atomicAdd(used,1);if(slot<capacity)out[slot]=d;
}
// Higher-selectivity follow-up on fossil collisions and stacks of three
// nearby placements accompanying the large blob.
__global__ void focused(U start,unsigned count,U*out,unsigned* used){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    U d=(start+i)*0xe3779b97f4a7c150ULL;
    Raw largeR(d+salt(20)),fr(d+salt(1));
    bool hasLarge=gate(largeR,20),hasFossil=gate(fr,1);
    if(!hasLarge && !hasFossil)return;
    Raw med(d+salt(19)),small(d+salt(18));
    Pos m=position(med,19),p=hasLarge?position(largeR,20):m;
    bool take=false;
    if(hasFossil){
        Pos f=position(fr,1);int rot=bounded(fr,4),idx=bounded(fr,8),bury=bounded(fr,10);
        const int xs[8]={3,5,7,9,6,7,5,4},zs[8]={13,13,13,13,7,5,5,4};
        int base=max(-54,f.y-15-bury);
        if(abs(f.x-p.x)<=(rot%2?zs[idx]:xs[idx])/2+1 && abs(f.z-p.z)<=(rot%2?xs[idx]:zs[idx])/2+1
            && p.y>=base-1 && p.y<=base+6)take=hasLarge || nearBuried(d,p)>0;
    }
    if(!take && hasLarge && p.y>=-58 && p.y<=4 && distance(m,p)<=4){
        int additional=nearBuried(d,p)+(distance(position(small,18),p)<=4);
        take=additional>=2;
    }
    if(take){unsigned slot=atomicAdd(used,1);if(slot<capacity)out[slot]=d;}
}
__global__ void spine(U start,unsigned count,U*out,unsigned* used){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    U d=(start+i)*0xe3779b97f4a7c150ULL;Raw r(d+salt(1));
    if(!gate(r,1))return;
    Pos f=position(r,1);int rot=bounded(r,4);
    if(bounded(r,8)!=3)return;
    int base=max(-54,f.y-15-bounded(r,10));if(base> -45)return;
    bool hit=false;
    for(int id=18;id<=21;id++){
        Raw oreR(d+salt(id));if(!gate(oreR,id))continue;
        Pos p=position(oreR,id);
        hit|=abs(f.x-p.x)<=(rot%2?7:5) && abs(f.z-p.z)<=(rot%2?5:7) && p.y>=base-1 && p.y<=base+6;
    }
    if(!hit)return;
    for(int j=0;j<123;j++)r.next(); // two nextInt(1) palette draws and 121 bone rolls
    int retained=0;for(int j=0;j<121;j++)retained+=fraction(r)<=0.1f;
    if(retained<20)return;
    unsigned slot=atomicAdd(used,1);if(slot<capacity)out[slot]=d;
}
struct AuditRow{U d;int n,id;};
__global__ void audit(const AuditRow* rows,int count,U* words,int stride){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    auto s=rows[i];Raw rng(s.d+salt(s.id));
    for(int j=0;j<s.n;j++)words[i*stride+j]=rng.next();
}
template<class T>T* alloc(size_t n){T* p;cudaCheck(cudaMalloc(&p,n*sizeof(T)));return p;}
void auditGpu(const char* path){
    std::ifstream in(path);std::vector<AuditRow> rows;std::vector<std::vector<std::pair<int,unsigned>>> expected;
    std::string line;int stride=0;
    while(std::getline(in,line)){std::istringstream s(line);char c;s>>c;
        if(c=='S'){int64_t d;int id;s>>d>>id;rows.push_back({U(d),0,id});expected.emplace_back();}
        if(c=='R'){int b;unsigned v;s>>b>>v;expected.back().emplace_back(b,v);stride=std::max(stride,++rows.back().n);}
    }
    if(rows.empty())throw std::runtime_error("empty trace");
    auto rd=alloc<AuditRow>(rows.size());auto wd=alloc<U>(rows.size()*stride);
    cudaCheck(cudaMemcpy(rd,rows.data(),sizeof(AuditRow)*rows.size(),cudaMemcpyHostToDevice));
    audit<<<(rows.size()+127)/128,128>>>(rd,rows.size(),wd,stride);
    std::vector<U>w(rows.size()*stride);cudaCheck(cudaMemcpy(w.data(),wd,w.size()*8,cudaMemcpyDeviceToHost));
    int n=0;for(size_t i=0;i<rows.size();i++)for(int j=0;j<rows[i].n;j++){
        auto [b,v]=expected[i][j];if((w[i*stride+j]>>(64-b))!=v)throw std::runtime_error("GPU word mismatch");n++;
    }
    fprintf(stderr,"GPU matched %d live draws across %zu placed features\n",n,rows.size());cudaFree(wd);cudaFree(rd);
}
int main(int argc,char**argv){
    if(argc==3 && std::string(argv[1])=="audit"){auditGpu(argv[2]);return 0;}
    bool focus=argc==4 && std::string(argv[3])=="focused";
    bool nearby=argc==4 && std::string(argv[3])=="near";
    bool spines=argc==4 && std::string(argv[3])=="spine";
    if(argc!=3 && !focus && !nearby && !spines){fprintf(stderr,"usage: diamond_miner START COUNT | audit TRACE\n");return 2;}
    U start=std::stoull(argv[1]),count=std::stoull(argv[2]);
    auto out=alloc<U>(capacity);auto used=alloc<unsigned>(1);std::vector<U>host(capacity);
    auto t=std::chrono::steady_clock::now();U hits=0;
    for(U base=0;base<count;){
        unsigned n=std::min<U>(1<<24,count-base),valid;
        cudaCheck(cudaMemset(used,0,4));
        if(spines)spine<<<(n+127)/128,128>>>(start+base,n,out,used);
        else if(focus)focused<<<(n+127)/128,128>>>(start+base,n,out,used);
        else if(nearby)mine<true><<<(n+127)/128,128>>>(start+base,n,out,used);
        else mine<false><<<(n+127)/128,128>>>(start+base,n,out,used);
        cudaCheck(cudaMemcpy(&valid,used,4,cudaMemcpyDeviceToHost));
        if(valid>capacity)throw std::runtime_error("output overflow");
        cudaCheck(cudaMemcpy(host.data(),out,valid*8,cudaMemcpyDeviceToHost));
        if(fwrite(host.data(),8,valid,stdout)!=valid)return 1;
        hits+=valid;base+=n;
    }
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    fprintf(stderr,"start=%llu tested=%llu hits=%llu seconds=%.3f billion_seeds_per_second=%.4f\n",(unsigned long long)start,(unsigned long long)count,(unsigned long long)hits,seconds,count/seconds/1e9);
}
