#include "common.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <string>
#include <fstream>
#include <cstring>
#include <omp.h>
#define CK(x) do{auto err=(x);if(err!=cudaSuccess){fprintf(stderr,"%s at %d\n",cudaGetErrorString(err),__LINE__);exit(2);}}while(0)
__constant__ Pair P[256],Q[32];
__constant__ U axisL[8],radius,phaseQ;
constexpr U bound=2*((1ull<<34)-1);
struct Output{U count, seeds[256], leaves, emptyRows, emptyRects;};
__device__ __forceinline__ U mid(U x){U z=x*I2;return z^(z>>27)^(z>>54);}
__device__ __forceinline__ U undoa(U v){return v^(v>>30)^(v>>60);}
__device__ __forceinline__ void verify(U yh,U yl,Output* out){
    U u=undoa(yl*I1);if(undoa(yh*I1)-u==G){U i=atomicAdd(&out->count,1ull);if(i<256)out->seeds[i]=u;}
}
__device__ __forceinline__ Pair start(const Pair* tab,U tile,Pair base){
    #pragma unroll
    for(int j=0;j<8;j++){Pair v=tab[j*256+((tile>>(8*j))&255)];base.h^=v.h;base.l^=v.l;}
    return base;
}
template<int J,int W,bool TOP> __device__ __forceinline__ void chunk(U x,U l,U z,Output* out){
    constexpr unsigned j=J^(J>>1),shift=TOP?56:0; constexpr U move=U(j)<<shift;
    U w=z+move*I2,y=w^(w>>27)^(w>>54),yl=mid(l^P[j].l);
    U d=(y-yl)*I1;
    if(d-(G-bound)<=2*bound)verify(y,yl,out);
    if constexpr(J+1<W)chunk<J+1,W,TOP>(x,l,z,out);
}
template<int W,bool TOP> __global__ void flat(const Pair* tab,Pair org,U limit,Output* out){
    for(U tile=U(blockIdx.x)*blockDim.x+threadIdx.x;tile<limit;tile+=U(gridDim.x)*blockDim.x){
        Pair v=start(tab,tile,org);
        constexpr int sh=TOP?56:0;
        // Force inner H positions to zero and translate the companion by the same coordinate change.
        unsigned initial=(v.h>>sh)&255;
        v.l^=P[initial].l;v.h^=U(initial)<<sh;
        for(unsigned g=0;g<256;g+=W){
            U x=v.h+(U(g)<<sh),l=v.l^P[g].l;
            chunk<0,W,TOP>(x,l,I2*x,out);
        }
    }
}
template<int J,int W,int ILP> __device__ __forceinline__ void gray_step(U(&l)[ILP],U z,Output* out){
    constexpr int code=J^(J>>1);
    U yh[ILP],yl[ILP];unsigned flags=0;
    #pragma unroll
    for(int i=0;i<ILP;i++){
        U w=z+(code+W*i)*I2;yh[i]=w^(w>>27)^(w>>54);yl[i]=mid(l[i]);
        unsigned high=((yh[i]-yl[i])*I1)>>32;
        unsigned lo=(G-bound)>>32,hi=(G+bound)>>32;
        if(high-lo<=hi-lo)flags|=1u<<i;
    }
    if(flags){
        #pragma unroll
        for(int i=0;i<ILP;i++)if(flags&(1u<<i))verify(yh[i],yl[i],out);
    }
    if constexpr(J+1<W){
        constexpr int flip=__builtin_ctz(J+1);
        #pragma unroll
        for(int i=0;i<ILP;i++)l[i]^=axisL[flip];
        gray_step<J+1,W,ILP>(l,z,out);
    }
}
template<int ILP> __global__ void gray(const Pair* tab,Pair org,U tiles,Output* out){
    constexpr int W=8;
    for(U tile=U(blockIdx.x)*blockDim.x+threadIdx.x;tile<tiles;tile+=U(gridDim.x)*blockDim.x){
        Pair v=start(tab,tile,org);v.l^=P[v.h&255].l;v.h&=~255ull;
        for(int g=0;g<256;g+=W*ILP){
            U l[ILP];
            #pragma unroll
            for(int i=0;i<ILP;i++)l[i]=v.l^P[g+i*W].l;
            gray_step<0,W,ILP>(l,(v.h+g)*I2,out);
        }
    }
}
template<int K> __device__ __forceinline__ unsigned tag(U x){
    constexpr U top=(~0ull)<<(64-K);
    constexpr U keep=~(top|(top>>27)|(top>>54));
    return unsigned(((mid(x)&keep)*(U(15289)*I1))>>(32-K)); // low 32 bits of the shifted product
}
template<int K,int MODE> __global__ void rectangle(const Pair* tab,Pair org,U tiles,Output* out){
    constexpr int W=1<<K;constexpr U m=(~0ull)>>K;
    unsigned row=threadIdx.x&(W-1);
    for(U group=(U(blockIdx.x)*blockDim.x+threadIdx.x)>>K;group<tiles;group+=U(gridDim.x)*(blockDim.x>>K)){
        Pair v=start(tab,group,org);Pair p=P[row],q=Q[row];
        U h=v.h^q.h,l=v.l^p.l;
        unsigned th=tag<K>(h)-unsigned(((U(15289)*G&m)>>(32-K)));
        unsigned tl=tag<K>(l);
        unsigned r=unsigned(radius>>(32-K))+3u;
        unsigned bits=0;
        #pragma unroll
        for(int j=0;j<W;j++){
            unsigned other=__shfl_xor_sync(~0u,tl,j);
            if(th-other+r<=2*r)bits|=1u<<j;
        }
        while(bits){
            unsigned j=__ffs(bits)-1;bits&=bits-1;Pair other=P[row^j];
            U yh=mid(h^other.h),yl=mid(v.l^other.l^q.l);
            if constexpr(MODE==1){if((yh-yl)*I1-(G-bound)>2*bound)continue;}
            verify(yh,yl,out);
        }
    }
}
__host__ __device__ constexpr U phase_radius(int k,U q) {
    U m=(~0ull)>>k;
    U r=q*bound;
    for(int j=27;j<64;j+=27){U v=(q*I1<<(64-k-j))&m;r+=((1ull<<k)-1)*(v<((-v)&m)?v:((-v)&m));}
    return r;
}
template<int K,U FREQ> __device__ __forceinline__ unsigned phase_tag(U cleared){
    return unsigned((cleared*(FREQ*I1))>>(32-K));
}
// Each lane holds the bitset for its own bin. A warp lookup retrieves all matching columns.
template<int K,int B,U FREQ> __device__ __forceinline__ unsigned match_phase(U yh,U yl){
    constexpr int W=1<<K;
    constexpr unsigned r=(phase_radius(K,FREQ)>>(32-K))+3;
    constexpr unsigned bins=1<<B;
    unsigned lane=threadIdx.x&31,local=lane&(W-1);
    unsigned tl=phase_tag<K,FREQ>(yl)>>(32-B);
    unsigned th=phase_tag<K,FREQ>(yh)-unsigned(((FREQ*G)&((~0ull)>>K))>>(32-K));
    unsigned same=~0u;
    #pragma unroll
    for(int b=0;b<B;b++){unsigned plane=__ballot_sync(~0u,tl&(1<<b));same&=(local&(1<<b))?plane:~plane;}
    unsigned first=(th-r)>>(32-B);
    constexpr unsigned count=2+(2ull*r-1)/(1ull<<(32-B));
    unsigned matches=0;
    #pragma unroll
    for(int i=0;i<count;i++)matches|=__shfl_sync(~0u,same,(first+i)&(bins-1),W);
    if constexpr(K<5)matches=(matches>>(lane&~(W-1)))&((1u<<W)-1u);
    return matches;
}
template<int K,int B,U FREQ> __device__ __forceinline__ unsigned prefix_phase(U yh,U yl){
    constexpr int W=1<<K,bins=1<<B;constexpr unsigned r=(phase_radius(K,FREQ)>>(32-K))+3;
    unsigned lane=threadIdx.x&31,bin=phase_tag<K,FREQ>(yl)>>(32-B);
    unsigned th=phase_tag<K,FREQ>(yh)-unsigned(((FREQ*G)&((~0ull)>>K))>>(32-K));
    unsigned prefix=~0u;
    #pragma unroll
    for(int b=0;b<B;b++){unsigned zeros=__ballot_sync(~0u,!(bin&(1u<<b)));prefix=lane&(1u<<b)?(zeros|prefix):(zeros&prefix);}
    unsigned before=(((th-r)>>(32-B))-1)&(bins-1),last=(th+r)>>(32-B);
    unsigned live=__shfl_sync(~0u,prefix,before,W)^__shfl_sync(~0u,prefix,last,W);
    if(before>=last)live=~live;
    if constexpr(K<5)live=(live>>(lane&~(W-1)))&((1u<<W)-1u);
    return live;
}
template<int K,int MODE,bool STATS=false> __global__ void warpjoin(const Pair* tab,Pair org,U tiles,Output* out){
    constexpr int W=1<<K;constexpr U top=(~0ull)<<(64-K),keep=~(top|(top>>27)|(top>>54));
    unsigned row=threadIdx.x&(W-1);
    U leaves=0,emptyRows=0,emptyRects=0;
    Pair p=tab[2048+row],q=tab[2080+row];
    for(U group=(U(blockIdx.x)*blockDim.x+threadIdx.x)>>K;group<tiles;group+=U(gridDim.x)*(blockDim.x>>K)){
        Pair v=start(tab,group,org);
        U h=v.h^q.h,l=v.l^p.l,yh=mid(h)&keep,yl=mid(l)&keep;
        unsigned bits;
        if constexpr(MODE==0){
            unsigned th=phase_tag<K,15289>(yh)-unsigned(((15289ull*G)&((~0ull)>>K))>>(32-K));
            unsigned tl=phase_tag<K,15289>(yl);
            constexpr unsigned r=(phase_radius(K,15289)>>(32-K))+3;
            bits=0;
            #pragma unroll
            for(int j=0;j<W;j++){unsigned other=__shfl_xor_sync(~0u,tl,j);if(th-other+r<=2*r)bits|=1u<<j;}
        }else if constexpr(MODE>=4){
            constexpr int B=MODE==7?K-1:K;
            bits=prefix_phase<K,B,15289>(yh,yl)&prefix_phase<K,B,289426>(yh,yl);
            if constexpr(MODE!=4)bits&=prefix_phase<K,B,12738>(yh,yl);
            if constexpr(MODE==6)bits&=prefix_phase<K,B,274137>(yh,yl);
        }else{
            bits=match_phase<K,K,15289>(yh,yl);
            if constexpr(MODE>=2)bits&=match_phase<K,K,289426>(yh,yl);
            if constexpr(MODE>=3)bits&=match_phase<K,K,12738>(yh,yl);
        }
        if constexpr(STATS){leaves+=__popc(bits);emptyRows+=!bits;emptyRects+=__all_sync(~0u,!bits);}
        while(bits){
            unsigned j=__ffs(bits)-1;bits&=bits-1;
            if constexpr(MODE==0)j^=row;
            Pair other=tab[2048+j];
            verify(mid(h^other.h),mid(v.l^other.l^q.l),out);
        }
    }
    if constexpr(STATS){
        for(int i=16;i;i>>=1){leaves+=__shfl_down_sync(~0u,leaves,i);emptyRows+=__shfl_down_sync(~0u,emptyRows,i);}
        if(!row){atomicAdd(&out->leaves,leaves);atomicAdd(&out->emptyRows,emptyRows);atomicAdd(&out->emptyRects,emptyRects);}
    }
}
__global__ void general(const Pair* tab,Pair org,U tiles,Output* out){
    for(U tile=U(blockIdx.x)*blockDim.x+threadIdx.x;tile<tiles;tile+=U(gridDim.x)*blockDim.x){
        Pair v=start(tab,tile,org);
        #pragma unroll 8
        for(int j=0;j<256;j++){U y=mid(v.h^P[j].h),yl=mid(v.l^P[j].l);if((y-yl)*I1-(G-bound)<=2*bound)verify(y,yl,out);}
    }
}
struct Row{U l,h;int rhs;};
struct Graph{Pair base;Basis axes;};
Graph solve(std::array<Row,64> rows){
    std::array<int,128> piv;piv.fill(-1);int r=0;
    auto bit=[](Row a,int j){return ((j<64?a.l:a.h)>>(j&63))&1;};
    for(int j=0;j<128&&r<64;j++){
        int m=r;while(m<64&&!bit(rows[m],j))m++;if(m==64)continue;
        std::swap(rows[m],rows[r]);for(int i=0;i<64;i++)if(i!=r&&bit(rows[i],j)){
            rows[i].l^=rows[r].l;rows[i].h^=rows[r].h;rows[i].rhs^=rows[r].rhs;
        }piv[j]=r++;
    }
    if(r!=64)throw std::runtime_error("observation not full rank");
    Graph g{};int a=0;
    auto set=[](Pair&v,int j){(j<64?v.l:v.h)|=1ull<<(j&63);};
    for(int j=0;j<128;j++)if(piv[j]>=0){if(rows[piv[j]].rhs)set(g.base,j);}
    else{auto&v=g.axes[a++];set(v,j);for(int t=0;t<128;t++)if(piv[t]>=0&&bit(rows[piv[t]],j))set(v,t);}
    return g;
}
int scan(int argc,char**argv){
    if(argc!=5){fprintf(stderr,"--scan MATRIX START BITS\n");return 2;}
    std::ifstream input(argv[2]);std::array<Row,64> rows;
    for(auto&r:rows){if(!(input>>std::hex>>r.l>>r.h>>r.rhs)||r.rhs<0||r.rhs>1)throw std::runtime_error("expected 64 left-mask right-mask rhs rows");}
    std::string extra;if(input>>extra)throw std::runtime_error("extra matrix input");
    U first=std::stoull(argv[3],nullptr,0);int bits=std::stoi(argv[4]);
    if(bits<0||bits>64||(first&mask(bits)))throw std::runtime_error("start must be aligned to slice size");
    Graph graph=solve(rows);Split chart(64,5,graph.axes);
    bool warp=!chart.shared;Basis axes=warp?chart.axes:graph.axes;int inner=warp?10:8;
    Pair pp[256]{},qq[32]{},table[2048+64]{};
    for(int i=0;i<(warp?32:256);i++)pp[i]=at(axes,i);
    if(warp)for(int i=0;i<32;i++){qq[i]=at(axes,U(i)<<5);table[2048+i]=pp[i];table[2080+i]=qq[i];}
    for(int j=0;j<8;j++)for(int i=1;i<256;i++){int col=inner+8*j+std::countr_zero(unsigned(i));table[256*j+i]=table[256*j+(i&(i-1))]^(col<64?axes[col]:Pair{});}
    Pair* dev;Output* output;CK(cudaMalloc(&dev,sizeof(table)));CK(cudaMalloc(&output,sizeof(Output)));
    CK(cudaMemcpy(dev,table,sizeof(table),cudaMemcpyHostToDevice));CK(cudaMemcpyToSymbol(P,pp,sizeof(pp)));
    cudaDeviceProp prop;CK(cudaGetDeviceProperties(&prop,0));Model f(64);
    auto print=[&](U u){U l=f.f(u),h=f.f(u+G);for(auto r:rows)if(((std::popcount(l&r.l)^std::popcount(h&r.h))&1)!=r.rhs)throw std::runtime_error("matrix verification failed");printf("%016llx\n",u);};
    auto batch=[&](auto&& self,U cursor,int p)->void{
        Pair org=graph.base^at(axes,cursor);
        if(p<inner){for(unsigned i=0;i<(1u<<p);i++){Pair v=org^at(axes,i);U u=f.u(v.l);if(f.f(u+G)==v.h)print(u);}return;}
        CK(cudaMemset(output,0,sizeof(Output)));U tiles=1ull<<(p-inner);
        if(warp)warpjoin<5,5><<<8*prop.multiProcessorCount,512>>>(dev,org,tiles,output);
        else general<<<16*prop.multiProcessorCount,128>>>(dev,org,tiles,output);
        CK(cudaGetLastError());Output result;CK(cudaMemcpy(&result,output,sizeof(result),cudaMemcpyDeviceToHost));
        if(result.count>256){self(self,cursor,p-1);self(self,cursor+(1ull<<(p-1)),p-1);}
        else for(U i=0;i<result.count;i++)print(result.seeds[i]);
    };
    int chunk=std::min(36,bits);using Wide=unsigned __int128;
    for(Wide n=0;n<(Wide(1)<<bits);n+=Wide(1)<<chunk){batch(batch,first+U(n),chunk);fflush(stdout);}
    CK(cudaFree(output));CK(cudaFree(dev));return 0;
}
__device__ __forceinline__ U mixword(U v){v=(v^(v>>30))*K1;v=(v^(v>>27))*K2;return v^(v>>31);}
__device__ __forceinline__ U forward(U v){v=(v^(v>>30))*K1;return (v^(v>>27))*K2;}
__global__ void audit_kernel(unsigned* errors){
    constexpr U top=~0ull<<59,keep=~(top|(top>>27)|(top>>54));
    unsigned lane=threadIdx.x&31,i=blockIdx.x*blockDim.x+threadIdx.x;
    U u=mixword(i*G),h=forward(u+G),l=forward(u);
    U yh=mid(h^(mixword(u)&top))&keep,yl=mid(l^(mixword(u+G)&top))&keep;
    unsigned a=prefix_phase<5,5,15289>(yh,yl),b=prefix_phase<5,5,289426>(yh,yl),c=prefix_phase<5,5,12738>(yh,yl);
    if(!((a&b&c)&(1u<<lane)))atomicAdd(errors,1u);
    unsigned bad=0;
    #pragma unroll 1
    for(int f=0;f<3;f++){
        U q=f==0?15289:f==1?289426:12738,rad=phase_radius(5,q);
        unsigned r=(rad>>27)+3,ht=unsigned((yh*(q*I1))>>27)-unsigned(((q*G)&(~0ull>>5))>>27),lt=unsigned((yl*(q*I1))>>27);
        unsigned begin=(ht-r)>>27,end=(ht+r)>>27,actual=f==0?a:f==1?b:c;
        for(unsigned j=0;j<32;j++){unsigned bin=__shfl_sync(~0u,lt,j)>>27;
            bool match=begin<=end?(bin>=begin&&bin<=end):(bin>=begin||bin<=end);bad+=match!=((actual>>j)&1);}
    }
    if(bad)atomicAdd(errors+1,bad);
}
int audit(){unsigned* dev;unsigned errors[2];CK(cudaMalloc(&dev,sizeof(errors)));CK(cudaMemset(dev,0,sizeof(errors)));
    audit_kernel<<<8192,256>>>(dev);CK(cudaMemcpy(errors,dev,sizeof(errors),cudaMemcpyDeviceToHost));
    printf("{\"plantings\":2097152,\"scalar_mask_bits\":201326592,\"misses\":%u,\"mask_disagreements\":%u}\n",errors[0],errors[1]);return !!(errors[0]||errors[1]);}

int main(int argc,char**argv){
    if(argc>1&&std::string(argv[1])=="--scan")return scan(argc,argv);
    if(argc==2&&std::string(argv[1])=="--audit")return audit();
    if(argc!=9){fprintf(stderr,"method bits seed block blocks_per_sm reps verify deficiency\n");return 2;}
    std::string method=argv[1];int bits=atoi(argv[2]),block=atoi(argv[4]),bp=atoi(argv[5]),reps=atoi(argv[6]),check=atoi(argv[7]),d=atoi(argv[8]);
    if(bits<10||bits>64||block%32||!reps||check&&bits>38||d<0||d>64)return 2;
    U seed=strtoull(argv[3],0,0);Model f(64);auto b=random_matrix(64,seed);
    U planted=randword(seed);Pair org{f.f(planted+G),f.f(planted)};Basis basis{};
    int k=0,inner=8;Pair pp[256]{},qq[32]{};U rad=0;std::array<Row,64> rows{};
    bool use_rect=method.starts_with("rect")||method.starts_with("warp");
    Graph graph{};
    if(method=="general"||d){
        auto mix=random_matrix(64,seed);auto lmat=random_matrix(64,seed);
        for(int j=0;j<64;j++){
            U l=lin(mix.col,lmat.col[j]&mask(64-d));
            U h=d<=32?lin(mix.col,b.col[j]&~mask(d)):b.col[j];
            for(int i=0;i<64;i++){rows[i].l|=(l>>i&1)<<j;rows[i].h|=(h>>i&1)<<j;}
        }
        for(auto&r:rows)r.rhs=(std::popcount(r.h&org.h)^std::popcount(r.l&org.l))&1;
        graph=solve(rows);
        for(auto r:rows)if(((std::popcount(r.l&graph.base.l)^std::popcount(r.h&graph.base.h))&1)!=r.rhs)throw std::runtime_error("RREF offset");
    }
    if(use_rect){
        k=method[4]-'0';if(k<2||k>5)return 2;
        if(d){Split g(64,k,graph.axes);if(g.shared)throw std::runtime_error("overlapping chart; use general scan");basis=g.axes;}
        else{Geometry g(64,k,b);if(g.rectangle_bits!=2*k)throw std::runtime_error("overlapping chart; use general scan");basis=g.v;}
        inner=2*k;Phase phase(64,k);rad=phase.rad;if(phase.q!=15289)throw std::runtime_error("unexpected q");
        for(int i=0;i<1<<k;i++){pp[i]=at(basis,i);qq[i]=at(basis,U(i)<<k);}
    }else if(method=="general"){
        basis=graph.axes;for(int i=0;i<256;i++)pp[i]=at(basis,i);
    }else{
        if(d)return 2;bool top=method.starts_with("top");for(int i=0;i<64;i++){int j=top?(i+56)%64:i;basis[i]={1ull<<j,b.col[j]};}
        for(int i=0;i<256;i++)pp[i]=at(basis,i);
    }
    org=org^at(basis,randword(seed)&mask(bits));
    Pair tab[8*256+64]{};for(int i=0;i<32;i++){tab[2048+i]=pp[i];tab[2080+i]=qq[i];}
    for(int j=0;j<8;j++)for(int i=1;i<256;i++){int col=inner+8*j+std::countr_zero(unsigned(i));tab[256*j+i]=tab[256*j+(i&(i-1))]^(col<64?basis[col]:Pair{});}
    Pair* dev;Output* out;CK(cudaMalloc(&dev,sizeof(tab)));CK(cudaMalloc(&out,sizeof(Output)));CK(cudaMemcpy(dev,tab,sizeof(tab),cudaMemcpyHostToDevice));CK(cudaMemcpyToSymbol(P,pp,sizeof(pp)));CK(cudaMemcpyToSymbol(Q,qq,sizeof(qq)));CK(cudaMemcpyToSymbol(radius,&rad,sizeof(rad)));
    U axesL[8];for(int i=0;i<8;i++)axesL[i]=basis[i].l;CK(cudaMemcpyToSymbol(axisL,axesL,sizeof(axesL)));
    cudaDeviceProp prop;CK(cudaGetDeviceProperties(&prop,0));int grid=bp*prop.multiProcessorCount;
    U tiles=1ull<<(bits-inner);
    auto launch=[&](U num){
        if(method=="general")general<<<grid,block>>>(dev,org,num,out);
        else if(method=="gray1")gray<1><<<grid,block>>>(dev,org,num,out);
        else if(method=="gray2")gray<2><<<grid,block>>>(dev,org,num,out);
        else if(method=="gray4")gray<4><<<grid,block>>>(dev,org,num,out);
        else if(method=="low8")flat<8,false><<<grid,block>>>(dev,org,num,out);
        else if(method=="low16")flat<16,false><<<grid,block>>>(dev,org,num,out);
        else if(method=="top8")flat<8,true><<<grid,block>>>(dev,org,num,out);
        else if(method=="top16")flat<16,true><<<grid,block>>>(dev,org,num,out);
        else if(method=="top32")flat<32,true><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp5m")warpjoin<5,5,true><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp30")warpjoin<3,0><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp31")warpjoin<3,1><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp32")warpjoin<3,2><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp33")warpjoin<3,3><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp40")warpjoin<4,0><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp41")warpjoin<4,1><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp42")warpjoin<4,2><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp43")warpjoin<4,3><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp50")warpjoin<5,0><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp51")warpjoin<5,1><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp52")warpjoin<5,2><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp53")warpjoin<5,3><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp44")warpjoin<4,4><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp45")warpjoin<4,5><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp46")warpjoin<4,6><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp47")warpjoin<4,7><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp54")warpjoin<5,4><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp55")warpjoin<5,5><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp56")warpjoin<5,6><<<grid,block>>>(dev,org,num,out);
        else if(method=="warp57")warpjoin<5,7><<<grid,block>>>(dev,org,num,out);
        else if(k==2)rectangle<2,0><<<grid,block>>>(dev,org,num,out);
        else if(k==3)rectangle<3,0><<<grid,block>>>(dev,org,num,out);
        else if(k==4)rectangle<4,0><<<grid,block>>>(dev,org,num,out);
        else if(k==5)rectangle<5,0><<<grid,block>>>(dev,org,num,out);
        else throw std::runtime_error("unknown method");
        CK(cudaGetLastError());
    };
    CK(cudaMemset(out,0,sizeof(Output)));launch(std::min(tiles,1ull<<15));CK(cudaDeviceSynchronize());
    cudaEvent_t a,z;CK(cudaEventCreate(&a));CK(cudaEventCreate(&z));Output result{};
    for(int r=0;r<reps;r++){CK(cudaMemset(out,0,sizeof(Output)));CK(cudaEventRecord(a));launch(tiles);CK(cudaEventRecord(z));CK(cudaEventSynchronize(z));float ms;CK(cudaEventElapsedTime(&ms,a,z));CK(cudaMemcpy(&result,out,sizeof(result),cudaMemcpyDeviceToHost));
        if(result.count>256||std::find(result.seeds,result.seeds+result.count,planted)==result.seeds+result.count)throw std::runtime_error("output overflow or missed planting");
        printf("{\"method\":\"%s\",\"bits\":%d,\"seed\":%s,\"d\":%d,\"block\":%d,\"grid\":%d,\"rep\":%d,\"ms\":%.9g,\"Bps\":%.9g,\"hits\":%llu}\n",method.c_str(),bits,argv[3],d,block,grid,r,ms,std::ldexp(1.,bits)/(ms*1.e6),result.count);fflush(stdout);
    }
    if(method=="warp5m")printf("{\"seed\":%s,\"bits\":%d,\"leaves\":%llu,\"empty_rows\":%llu,\"empty_rects\":%llu}\n",argv[3],bits,result.leaves,result.emptyRows,result.emptyRects);
    if(check){
        // Independent of D, phase gates, inverse left round, and GPU coordinate order.
        std::vector<U> ref;
        auto begin=std::chrono::steady_clock::now();
        #pragma omp parallel for schedule(static)
        for(U group=0;group<(1ull<<(bits-10));group++){
            Pair anchor=org^at(basis,group<<10);Pair v=anchor;
            for(unsigned i=0;i<1024;i++){
                U u=f.u(v.h)-G;
                if(f.f(u)==v.l){
                    if(method=="general"||d)for(auto r:rows)if(((std::popcount(r.l&v.l)^std::popcount(r.h&v.h))&1)!=r.rhs)abort();
                    #pragma omp critical
                    ref.push_back(u);
                }
                if(i<1023)v=v^basis[std::countr_zero(i+1)];
            }
        }
        std::sort(ref.begin(),ref.end());std::sort(result.seeds,result.seeds+result.count);
        if(ref.size()!=result.count||!std::equal(ref.begin(),ref.end(),result.seeds))throw std::runtime_error("GPU and CPU disagree");
        printf("{\"verified\":\"%s\",\"bits\":%d,\"seed\":%s,\"d\":%d,\"cpu_s\":%.9g,\"hits\":%zu}\n",method.c_str(),bits,argv[3],d,std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count(),ref.size());
    }
}
