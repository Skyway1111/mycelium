#include "gpu_lock.hpp"
// Reuse the Wave 2 fragment table and Euclidean dual-box screen.
#define main wave2_cli
#include "../deco_w2_crazy_mc_hunter/lattice_finder_v2.cu"
#undef main
#include "../deco_w4_mega_diamond_vein/rng.hpp"

struct Target {u64 seed; int size,faces,x0,y0,z0,x1,y1,z1;};
struct Hot {u64 seed,world; int x,z,weight,fossil;};
struct Counts {unsigned box,hot,marginal; unsigned long long actual,near,primary,near256;};
__constant__ Target meta[512];
struct Pair {u64 world;unsigned target;};
constexpr unsigned pairCap=1<<20;

__global__ void shortlist(const Keys* keys,u64 start,unsigned n,int k,Pair* pairs,Counts* counts){
    unsigned lane=threadIdx.x&31,i=blockIdx.x*warps+threadIdx.x/32;

    // Read contiguous, cached target seeds without serialized constant-memory lane loads.
    extern __shared__ u64 d[];
    for(int j=threadIdx.x;j<k;j+=blockDim.x)d[j]=meta[j].seed>>4;
    __syncthreads();
    if(i>=n)return;
    Keys q=keys[i];u64 high=start+i;
    for(int j=lane;j<k;j+=32){
        u64 rhs=high^d[j];
        if(((rhs*q.row+q.row_bound)&mask)>2*q.row_bound)continue;
        if(((rhs*q.column+q.column_bound)&mask)>2*q.column_bound)continue;
        unsigned slot=atomicAdd(&counts->box,1u);
        if(slot<pairCap)pairs[slot]={(high<<4)|10,unsigned(j)};
    }
}

__device__ int boxDist(int x,int y,int z,Target t){
    return max(max(max(t.x0-x,x-t.x1),max(t.y0-y,y-t.y1)),max(t.z0-z,z-t.z1));
}
__device__ int proximity(Pos p,int dx,int dz,Target t){
    return max(0,7-max(0,boxDist(p.x+dx-1,p.y-1,p.z+dz-1,t)));
}
struct Weight {int ore,fossil;};
__device__ Weight overlap(U d,int dx,int dz,Target t){
    Raw b(d+salt(21));int value=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        value+=8*proximity(position(b,21),dx,dz,t);
        if(j<3){
            b.next();bounded(b,3);bounded(b,3);
            #pragma unroll
            for(int k=0;k<16;k++)b.next();
        }
    }
    Raw m(d+salt(19)),s(d+salt(18)),l(d+salt(20)),f(d+salt(1));
    value+=8*proximity(position(m,19),dx,dz,t);
    // A first small attempt entirely below the floor consumes no discard floats.
    Pos small=position(s,18);
    for(int j=0;j<7;j++){
        value+=3*proximity(small,dx,dz,t);
        if(small.y>=-65 || j==6)break;
        s.next();bounded(s,3);bounded(s,3);
        #pragma unroll
        for(int k=0;k<8;k++)s.next();
        small=position(s,18);
    }
    if(gate(l,20))value+=15*proximity(position(l,20),dx,dz,t);
    int fossil=0;
    if(gate(f,1)){
        Pos p=position(f,1);int rot=bounded(f,4),idx=bounded(f,8);
        constexpr int xs[]={3,5,7,9,6,7,5,4},zs[]={13,13,13,13,7,5,5,4};
        int rx=(rot%2?zs[idx]:xs[idx])/2,rz=(rot%2?xs[idx]:zs[idx])/2;
        int y=max(-54,p.y-15-bounded(f,10));int x=p.x+dx,z=p.z+dz;
        if(x+rx>=t.x0-2 && x-rx<=t.x1+2 && z+rz>=t.z0-2 && z-rz<=t.z1+2 && y+7>=t.y0 && y<=t.y1+1)fossil=1;
    }
    return {value,fossil};
}
#include "solid_origins.cuh"
struct Marginal{U world;int x,z,weight,target;};
__global__ void recover(const Pair* pairs,Counts* count,Hot*out,Marginal* pending,int radius,int cutoff,int fossilCut,int nearRadius,int primaryCut,bool useRefinement){
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<count->box && i<pairCap;i+=blockDim.x*gridDim.x){
        Pair p=pairs[i];Target t=meta[p.target];auto ab=Coefficients::for_seed(p.world);
        Query q=Query::prepare(ab,radius);
        U m=p.world^t.seed;auto points=q.enumerate(m>>4,radius);
        if(!points.count)continue;
        atomicAdd(&count->actual,(unsigned long long)points.count);
        if(p.target==0)atomicAdd(&count->primary,(unsigned long long)points.count);
        auto w=overlap((m-16*ab.a)^p.world,-16,0,t);
        auto n=overlap((m-16*ab.b)^p.world,0,-16,t);
        auto nw=overlap((m-16*ab.a-16*ab.b)^p.world,-16,-16,t);
        int weight=w.ore+n.ore+nw.ore, fos=w.fossil|n.fossil|nw.fossil;
        for(auto pt:points){
            bool near=abs64(pt.x)<=128 && abs64(pt.z)<=128;
            if(near)atomicAdd(&count->near,1ULL);
            bool r256=abs64(pt.x)<=256 && abs64(pt.z)<=256;
            if(r256)atomicAdd(&count->near256,1ULL);
            int fossilThreshold=p.target==0?primaryCut:fossilCut;
            if(!(nearRadius==256?r256:near) && weight<cutoff && !(fos && weight>=fossilThreshold)){
                if(useRefinement && weight>=55 && !fos){
                    unsigned slot=atomicAdd(&count->marginal,1u);
                    if(slot<capacity)pending[slot]={p.world,int(pt.x),int(pt.z),weight,int(p.target)};
                }
                continue;
            }
            unsigned slot=atomicAdd(&count->hot,1u);
            if(slot<capacity)out[slot]={t.seed,p.world,int(pt.x),int(pt.z),weight,fos};
        }
    }
}

__global__ void refineMarginals(const Marginal* pending,Counts* count,Hot* out,int cutoff){
    for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<count->marginal && i<capacity;i+=blockDim.x*gridDim.x){
        auto p=pending[i];auto t=meta[p.target];auto ab=Coefficients::for_seed(p.world);U m=t.seed^p.world;
        int score=p.weight+hiddenOrigins((m-16*ab.a)^p.world,-16,0,t)
                          +hiddenOrigins((m-16*ab.b)^p.world,0,-16,t)
                          +hiddenOrigins((m-16*ab.a-16*ab.b)^p.world,-16,-16,t);
        if(score<cutoff)continue;
        unsigned slot=atomicAdd(&count->hot,1u);if(slot<capacity)out[slot]={t.seed,p.world,p.x,p.z,score,0};
    }
}

#ifndef FUSED_LIBRARY
#include "euclid_table.cuh"
int main(int argc,char**argv){
    GpuLock gpu;
    if(argc!=7 && argc!=8){fprintf(stderr,"usage: fused_hunter TARGETS START COUNT RADIUS WEIGHT FOSSIL_WEIGHT [legacy128|legacy256|solid65]\n");return 2;}
    std::string mode=argc==8?argv[7]:"full";
    if(mode!="full" && mode!="legacy128" && mode!="legacy256" && mode!="solid65")return 2;
    bool refine=mode=="full" || mode=="solid65";int nearRadius=mode=="legacy128"?128:256;
    std::ifstream in(argv[1]);std::vector<Target> targets;Target t;int64_t signedSeed;
    while(in>>signedSeed>>t.size>>t.faces>>t.x0>>t.y0>>t.z0>>t.x1>>t.y1>>t.z1){
        t.seed=U(signedSeed);if((t.seed&15)!=10)return 2;targets.push_back(t);
    }
    if(!in.eof() || targets.empty() || targets.size()>512)return 2;
    u64 start=number(argv[2]),total=number(argv[3]);int radius=atoi(argv[4]),cutoff=atoi(argv[5]),fossilCut=atoi(argv[6]);
    if(radius<1 || radius>max_radius || start>modulus || total>modulus-start)return 2;
    constexpr unsigned slab=1<<23;
    Array<Keys> keys(slab);Array<Fragments> tables(slab/matrix+2);Array<Pair> pairs(pairCap);Array<Hot> hot(capacity);Array<Counts> stats(1);Array<Marginal> pending(capacity);
    auto jt=euclidTable();Array<Jump> jump(jt.size());check(cudaMemcpy(jump.ptr,jt.data(),jt.size()*sizeof(Jump),cudaMemcpyHostToDevice));
    bool useJump=std::getenv("W5_CLASSIC_EUCLID")==nullptr;
    check(cudaMemcpyToSymbol(meta,targets.data(),targets.size()*sizeof(Target)));
    auto timer=Clock::now();u64 actual=0,selected=0,near=0,primary=0,near256=0,boxes=0;
    std::vector<Hot> host(capacity);
    for(u64 offset=0;offset<total;){
        u64 h=start+offset;unsigned n=std::min<u64>(slab,total-offset);
        unsigned mats=(h%matrix+n+matrix-1)/matrix;
        fragments<<<mats,rows>>>(tables.ptr,h-h%matrix,10);
        if(useJump)prepareJump<<<(n+255)/256,256>>>(tables.ptr,keys.ptr,jump.ptr,h,n,radius,(modulus/2)/u64(radius));
        else prepare<<<(n+255)/256,256>>>(tables.ptr,keys.ptr,h,n,10,radius,(modulus/2)/u64(radius));
        check(cudaMemset(stats.ptr,0,sizeof(Counts)));
        shortlist<<<(n+warps-1)/warps,threads,targets.size()*8>>>(keys.ptr,h,n,targets.size(),pairs.ptr,stats.ptr);
        recover<<<256,128>>>(pairs.ptr,stats.ptr,hot.ptr,pending.ptr,radius,cutoff,fossilCut,nearRadius,mode=="full"?std::min(24,fossilCut):fossilCut,refine);
        refineMarginals<<<32,64>>>(pending.ptr,stats.ptr,hot.ptr,cutoff);
        Counts c;check(cudaMemcpy(&c,stats.ptr,sizeof(c),cudaMemcpyDeviceToHost));
        if(c.box>pairCap || c.hot>capacity || c.marginal>capacity)throw std::runtime_error("output overflow");
        if(c.hot){check(cudaMemcpy(host.data(),hot.ptr,c.hot*sizeof(Hot),cudaMemcpyDeviceToHost));
            for(unsigned j=0;j<c.hot;j++){
                auto r=host[j];
                if(Coefficients::for_seed(r.world).forward(r.world,r.x,r.z)!=r.seed)throw std::runtime_error("forward mismatch");
                printf("%ld\t%ld\t%d\t%d\t%d\t%d\n",i64(r.seed),i64(r.world),r.x,r.z,r.weight,r.fossil);
            }
        }
        offset+=n;actual+=c.actual;selected+=c.hot;near+=c.near;primary+=c.primary;near256+=c.near256;boxes+=c.box;
    }
    fprintf(stderr,"mode=%s jump=%d refine=dense-solid start=%lu worlds=%lu targets=%zu radius=%d cutoff=%d fossilCut=%d boxes=%lu realizations=%lu primary=%lu near128=%lu near256=%lu hot=%lu seconds=%.4f\n",mode.c_str(),useJump,start,total,targets.size(),radius,cutoff,fossilCut,boxes,actual,primary,near,near256,selected,seconds(timer));
}

#endif
