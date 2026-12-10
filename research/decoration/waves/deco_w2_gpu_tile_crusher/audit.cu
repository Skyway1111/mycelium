#define TILE_AUDIT
#include "solver.cu"
struct Audit {
    Output* dev;
    U count;
    Audit(int bits):count(U(1)<<bits) { CK(cudaMalloc(&dev,sizeof(Output))); }
    void clear(){ CK(cudaMemset(dev,0,sizeof(Output))); }
    void finish(const char* kind,int x,int z,U base,U n){
        Output o; CK(cudaGetLastError()); CK(cudaMemcpy(&o,dev,sizeof(o),cudaMemcpyDeviceToHost));
        printf("%s,%d,%d,%llu,%llu,%llu\n",kind,x,z,(unsigned long long)base,(unsigned long long)n,o.count);
        fflush(stdout);
        if(o.count) throw std::runtime_error("fresh-target mismatch");
    }
    template<int B,int L,int M> void tile(int x,int z,const char* mode,U base) {
        Params p=params(base*X+G,x,z); configure(p,mode); clear();
        base=(base&mask(64-p.f))&~(U(128*Geometry<B>::N)-1);
        square<B,L,M,4,128,true><<<count/(128*Geometry<B>::N),128>>>(base>>(2*B),p,dev);
        finish(mode,x,z,base,count);
    }
    template<int B,int M,int Block,int UO,bool Fixed,bool Full=false> void sparseTest(int x,int z,const char* name,U base) {
        Params p=params(base*X+G,x,z); configure(p,name); clear();
        constexpr U width=Block*Geometry<B>::N;
        base=(base&mask(64-p.f))&~(width-1);
        if constexpr(Full) sparseFull<B,M,UO,Block,Fixed,true><<<count/width,Block>>>(base>>(2*B),p,dev);
        else sparse<B,M,UO,Block,Fixed,true><<<count/width,Block>>>(base>>(2*B),p,dev);
        finish(name,x,z,base,count);
    }
    template<int M,int R,int C,int E,int UO> void rect(int x,int z,const char* mode,U base) {
        Params p=params(base*X+G,x,z); configure(p,mode); clear();
        base=(base&mask(64-p.f))&~((U(R)<<C)-1);
        tiled<R,C,M,UO,E,256,32,true><<<count/(256*R),256>>>(base,p,dev);
        finish(mode,x,z,base,count);
    }
};
__global__ void refAll(U base,Params p,Output* out){
    U w=((base+U(blockIdx.x)*blockDim.x+threadIdx.x)<<p.f)|p.residue;
    int64_t a,b; original::compute_ab(w^X,a,b);
    if(((U(a)*U(int64_t(int32_t(p.x)))*16+U(b)*U(int64_t(int32_t(p.z)))*16)^w)==p.dec){
        auto i=atomicAdd(&out->count,1ull); if(i<32) out->hits[i]=w;
    }
}
// Deposit rank bits independently of the host/tile mask arithmetic.
template<int B> __global__ void originalRank(U begin,U count,Params p,Output* out) {
    U i=U(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=count) return;
    U ordinal=begin+i, tail=ordinal>>(2*B), world=p.residue;
    #pragma unroll
    for(int j=0;j<64;j++) {
        if(j<p.f) continue;
        U raw=0;
        if(j>=30-B && j<30) raw=((ordinal>>(j-(30-B)))^(X>>j))&1;
        else if(j>=60-B && j<60) raw=((ordinal>>(B+j-(60-B)))^(X>>j))&1;
        else {raw=tail&1; tail>>=1;}
        world|=raw<<j;
    }
    int64_t a,b; original::compute_ab(world^X,a,b);
    if(((U(a)*U(int64_t(int32_t(p.x)))*16+U(b)*U(int64_t(int32_t(p.z)))*16)^world)==p.dec){
        auto pos=atomicAdd(&out->count,1ull); if(pos<32) out->hits[pos]=world;
    }
}
int main(int argc,char**argv) try {
    Audit audit(argc==2?atoi(argv[1]):28);
    if(argc==7){
        Params p=params(number(argv[1]),int64_t(number(argv[2])),int64_t(number(argv[3])));
        U first=number(argv[4]),n=number(argv[5]); int b=atoi(argv[6]);
        if(!n || n>(U(1)<<31) || b<3 || b>8 || p.f>30-b) return 2;
        audit.clear();
        #define ORANK(B) if(b==B) originalRank<B><<<(n+255)/256,256>>>(first,n,p,audit.dev)
        ORANK(3); ORANK(4); ORANK(5); ORANK(6); ORANK(7); ORANK(8);
        Output o; CK(cudaMemcpy(&o,audit.dev,sizeof(o),cudaMemcpyDeviceToHost));
        if(o.count>32) return 3;
        for(unsigned i=0;i<o.count;i++) printf("seed %llu\n",(unsigned long long)o.hits[i]);
        return 0;
    }
    if(argc==4){
        Params p=params(number(argv[1]),int64_t(number(argv[2])),int64_t(number(argv[3])));
        if(p.f!=25) return 2;
        audit.clear();
        for(U i=0;i<(U(1)<<39);i+=U(1)<<32) refAll<<<1u<<24,256>>>(i,p,audit.dev);
        Output o; CK(cudaMemcpy(&o,audit.dev,sizeof(o),cudaMemcpyDeviceToHost));
        if(o.count>32) return 3;
        for(unsigned i=0;i<o.count;i++) printf("seed %llu\n",(unsigned long long)o.hits[i]);
        return 0;
    }
    if(audit.count<(U(1)<<24) || audit.count>(U(1)<<31)) return 2;
    if(argc==3 && std::string(argv[1])=="sparse"){
        audit.count=U(1)<<atoi(argv[2]);
        if(audit.count<(U(1)<<24) || audit.count>(U(1)<<30)) return 2;
        puts("method,x,z,first_rank,fresh_targets,errors");
        U s=0x9a82654ef8780000ull;
        audit.sparseTest<5,55,128,32,true>(5,7,"hiFreePartial55Sparse5u32",s);
        audit.sparseTest<6,55,128,32,true>(42,-18,"hiFreePartial55Sparse6u32",s*3);
        audit.sparseTest<6,55,128,32,false>(-512,1024,"hiFreePartial55Sparse6u32",s*5);
        audit.sparseTest<7,55,256,8,true>(5,7,"hiFreePartial55Ext7x256u8",s*7);
        audit.sparseTest<7,60,256,8,true,true>(5,7,"hiFreePartial60Cap7u8",s*10);
        audit.sparseTest<8,55,256,32,false>(5,7,"hiFreePartial55Ext8x256u32",s*11);
        audit.sparseTest<6,32,128,32,false>(-135789,51233,"hiExactSparse6",s*13);
        audit.sparseTest<6,22,128,32,true>(5,256,"axSparse6",s*14);
        audit.sparseTest<6,29,128,32,true>(17,0,"hiXSparse6",s*15);
        audit.sparseTest<6,33,128,32,true>(0,17,"hiZSparse6",s*17);
        audit.sparseTest<5,29,128,32,false>(1048576,0,"hiXSparse5",s*19);
        return 0;
    }
    puts("method,x,z,first_rank_or_prefix,fresh_targets,errors");
    U start=0x1c827db265798000;
    audit.tile<3,0,35>(5,7,"compactTile3Reg",0);
    audit.tile<4,1,30>(42,-18,"hiTile4Sm",start);
    audit.tile<5,2,35>(-135789,51233,"compactTile5Hi",~start);
    audit.tile<6,0,30>(5,7,"hiTile6Reg",start/2);
    audit.tile<5,1,29>(17,0,"hiXTile5",start*3);
    audit.tile<4,0,33>(0,17,"hiZTile5",~start/2);
    audit.tile<6,1,31>(-512,1024,"hiFloorTile5",start*7);
    audit.tile<5,0,37>(5,256,"foldTile5",~start*9);
    audit.rect<30,256,16,5,32>(5,7,"hiFastPerm32",0);
    audit.rect<30,256,16,5,32>(42,-18,"hiFastPerm32",start);
    audit.rect<29,256,16,5,8>(17,0,"hiFastX",~start);
    audit.rect<33,256,16,5,8>(0,17,"hiFastZ",start*3);
    audit.rect<32,256,16,5,8>(-135789,51233,"hiExactFast",start*7);
    audit.rect<30,64,8,2,4>(-512,1024,"hiMid",~start*9);
    audit.rect<34,256,16,2,4>(5,7,"hiFusion",~start/2);
    audit.rect<30,256,16,2,8>(5,256,"hiRough8",start/2);
    audit.rect<49,256,16,6,32>(5,7,"hiFreeWarp",start*5);
    audit.rect<46,256,16,5,32>(-135789,51233,"hiSumWarp",~start*7);
    audit.rect<47,256,16,5,32>(-135789,51233,"hiSumSplitWarp",start*13);
    audit.rect<49,64,8,6,32>(-512,1024,"hiFreeMidWarp",~start*11);
    audit.rect<49,512,15,6,32>(5,7,"hiFreeR512C15E6",~start*3);
    audit.rect<49,512,15,6,32>(42,-18,"hiFreeR512C15E6",start*11);
    audit.rect<22,512,15,6,32>(5,256,"axwideVec",start*17);
    audit.rect<29,256,16,6,32>(17,0,"hiXVec",start*19);
    audit.rect<33,256,16,6,32>(0,17,"hiZVec",start*23);
    audit.rect<32,256,16,6,32>(-135789,51233,"hiExactVec",start*27);
    audit.rect<60,512,15,6,32>(5,7,"hiFreePartial60",~start*29);
    audit.rect<55,512,15,6,32>(42,-18,"hiFreePartial55",start*31);
    audit.tile<5,0,22>(5,256,"axTile5",start*33);
    Params p=params(start,1048576,0); configure(p,"hiXStrip32"); audit.clear();
    U base=(start&mask(64-p.f))&~U(4095);
    strip<32,29,32,0,128,true><<<audit.count/4096,128>>>(base,p,audit.dev);
    audit.finish("hiXStrip32",1048576,0,base,audit.count);
    return 0;
} catch(const std::exception&e){fprintf(stderr,"%s\n",e.what()); return 1;}
