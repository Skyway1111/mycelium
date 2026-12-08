#include <cuda_runtime.h>
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
using U=uint64_t;
using W=uint32_t;
constexpr U G=0x9e3779b97f4a7c15ull, X=0x6a09e667f3bcc909ull;
constexpr U M1=0xbf58476d1ce4e5b9ull,M2=0x94d049bb133111ebull;
#define HD __host__ __device__ __forceinline__
#define DEV __device__ __forceinline__
#define CK(e) do { auto error=(e); if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error)); } while(0)
HD U mask(int n) {return n==64?~U(0):(U(1)<<n)-1;}
HD U rot(U x,int r) {return (x<<r)|(x>>(64-r));}
HD U prod(U x){x=(x^(x>>30))*M1;return (x^(x>>27))*M2;}
HD U mixed(U x){return x^(x>>31);}
struct State { U l,h; };
HD W draw(State& s) {
    W a=(rot(s.l+s.h,17)+s.l)>>32;
    U t=s.l^s.h;s={rot(s.l,49)^t^(t<<21),rot(t,28)};return a;
}
HD U jlong(State& s){W a=draw(s),b=draw(s);return ((U(a)<<32)+U(int64_t(int32_t(b))))|1;}
struct Params { U dec,res,x,z;int f; };
HD U forward(U w,const Params& p) {
    U u=w^X;State s{mixed(prod(u)),mixed(prod(u+G))};
    U a=jlong(s),b=jlong(s);return w^(16*(a*p.x+b*p.z));
}
struct Out { unsigned long long n; U hit[32]; };
DEV void verify(U w,const Params& p,Out* out) {
    if(forward(w,p)==p.dec){auto i=atomicAdd(&out->n,1ull);if(i<32)out->hit[i]=w;}
}
DEV W xor3(W a,W b,W c){W v;asm("lop3.b32 %0,%1,%2,%3,0x96;":"=r"(v):"r"(a),"r"(b),"r"(c));return v;}
DEV W residual(U x,U y,W bias) {
    U l=mixed(x),h=mixed(y),t=l^h, rr=rot(l,49),v=t<<21;
    U a=U(xor3(rr,t,v))|(U(xor3(rr>>32,t>>32,v>>32))<<32);
    U b=rot(t,28),u=a^b;
    W av=W(l)+W(h)+W(l>>17);
    W bv=xor3(rot(a,49),u,W(u)<<21)+W(rot(u,28))+xor3(a>>32,u>>17,W(u)<<4);
    return 5*av+7*bv+bias;
}
template<int B> struct Tile {
    static constexpr int N=1<<B,J=60-B,M=30-B,S=J-27,H=1<<(B+4),stride=H+N;
    static constexpr U field=N-1,holes=(field<<M)|(field<<J);
    HD static U outside(U tile,const Params& p) {
        U packed=(tile<<p.f)|p.res;
        return ((packed&mask(M))|((packed&(mask(J-B)^mask(M)))<<B)|((packed&~mask(J-B))<<(2*B)))^(X&~holes);
    }
    HD static U seed(U ordinal,const Params& p) {
        return (outside(ordinal>>(2*B),p)|((ordinal&field)<<M)|(((ordinal>>B)&field)<<J))^X;
    }
    HD static U rank(U w,const Params& p){
        U u=w^X, packed=(w&mask(M))|((w&(mask(J)^mask(M+B)))>>B)|((w&~mask(J+B))>>(2*B));
        return ((packed>>p.f)<<(2*B))|(((u>>J)&field)<<B)|((u>>M)&field);
    }
};
template<int B> __global__ void corrections(U* lut) {
    using T=Tile<B>;W i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<T::H*T::stride){W d=i/T::stride,t=(W(M1)*(i%T::stride))&(T::H-1);
        lut[i]=M2*((U(t)<<T::J)|(U(d^t)<<T::S));}
}
template<int B> __global__ void directory(W* map) {
    using T=Tile<B>;constexpr W N=T::N; W i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=4*N*N)return;
    W k=i&(N-1),q=(i>>B)&(N-1),chart=i>>(2*B);
    W edge=(-W((G>>T::M)+(chart>>1)))&(N-1);
    W q0=((G>>T::J)+(chart&1))&(N-1),sum=q+q0;
    map[i]=16*(256*(sum>>B)+((((k^q)-edge)^sum)&(N-1)));
}
struct Anchor { U z; W row; };
template<int B> DEV Anchor anchor(U outside,W key,W top) {
    using T=Tile<B>;
    U v=((outside^(outside>>30))&mask(T::J)&~(T::field<<T::M))|(U(key)<<T::M);
    U y=v*M1, yl=y&mask(T::J);
    W d=(yl>>T::S)&(T::H-1);
    constexpr W inv=[](){W i=W(M1);for(int n=0;n<5;n++)i*=2-W(M1)*i;return i;}();
    W r=(W(y>>T::J)*inv+top)&(T::H-1);
    return {((yl^(yl>>27))&~(U(T::H-1)<<T::S))*M2,d*T::stride+r};
}
template<int B,int Unroll> __global__ __launch_bounds__(256,6)
void lookup(U tileBase,Params p,Out* out,const U* __restrict__ lut,const W* __restrict__ map){
    using T=Tile<B>;constexpr W N=T::N;
    __shared__ uint4 rows[2][256];
    W k=threadIdx.x&(N-1), group=threadIdx.x-k;
    U base=T::outside(tileBase+U(blockIdx.x)*(256/N)+group/N,p),tr=base+G;
    W edge=(-W(tr>>T::M))&(N-1);
    U pivot=(tr&~(T::field<<T::M))+(U(edge!=0)<<(T::M+B));
    W q0=W(pivot>>T::J)&(N-1);
    Anchor a=anchor<B>(base,k,W(base>>T::J));
    W g=32*blockIdx.y;
    asm("" : "+l"(a.z));
    for(int d=0;d<2;d++){
        U side=(pivot&~(T::field<<T::J))+(U(d)<<(T::J+B));
        Anchor h=anchor<B>(side,k,W(pivot>>T::J));
        U ptr=reinterpret_cast<U>(lut+h.row+g);
        rows[d][threadIdx.x]=make_uint4(W(h.z),W(h.z>>32),W(ptr),W(ptr>>32));
    }
    __syncthreads();
    if(!g)for(W pp=0;pp<edge;pp++)verify((base|(U(pp)<<T::M)|(U(pp^k)<<T::J))^X,p,out);
    constexpr W errLo=6*32768+12,span=12*32768+12*32768;
    W bias=errLo-(W((base^X^p.dec)>>36)<<15);
    W chart=2*(((-edge-W(G>>T::M))&(N-1)))+((q0-W(G>>T::J))&(N-1));
    const W* column=map+chart*N*N+k;
    W sharedBase=__cvta_generic_to_shared(&rows[0][group]);
    {
        W nearest=~0u;
        #pragma unroll Unroll
        for(W bit=0;bit<32;bit++){
            W q=g+bit;
            U hz,ptr,x,y,dx,dy; W addr=sharedBase+column[q*N];
            asm("ld.shared.v2.u64 {%0,%1},[%2];":"=l"(hz),"=l"(ptr):"r"(addr));
            dx=lut[a.row+q];
            asm("ld.global.nc.u64 %0,[%1];":"=l"(dy):"l"(ptr+8*bit));
            asm("add.u64 %0,%1,%2;":"=l"(x):"l"(a.z),"l"(dx));
            asm("add.u64 %0,%1,%2;":"=l"(y):"l"(hz),"l"(dy));
            W localBias=bias;
            if constexpr(B==8) localBias^=(q&1)<<31;
            nearest=min(nearest,residual(x,y,localBias));
        }
        W todo=__ballot_sync(~0u,nearest<=span);
        while(todo){
            W src=__ffs(todo)-1, key=__shfl_sync(~0u,k,src);
            W q=g+(threadIdx.x&31);
            if((q^key)>=edge)verify((base|(U(q^key)<<T::M)|(U(q)<<T::J))^X,p,out);
            todo&=todo-1;
        }
    }
}
template<int B,bool Sparse> __global__ void exact(U first,U count,Params p,Out* out) {
    U i=U(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count)verify(Sparse?Tile<B>::seed(first+i,p):(p.f==64?p.res:((first+i)<<p.f)|p.res),p,out);
}
#include "four_carry.inc"
struct Runner {
    Params p; Out* out; U* lut; W* map; bool all=false;
    cudaEvent_t begin=nullptr,end=nullptr;
    double milliseconds=0,setup=0;
    void startTiming(){if(begin)CK(cudaEventRecord(begin));}
    void endTiming(){
        if(!begin)return;
        CK(cudaEventRecord(end));CK(cudaEventSynchronize(end));
        float elapsed;CK(cudaEventElapsedTime(&elapsed,begin,end));milliseconds+=elapsed;
    }
    template<int B> void launch(U first,U count) {
        using T=Tile<B>;
        bool sparse=p.x==5 && p.z==7;
        for(U end=first+count;first<end;){
            U n=std::min(end-first,U(1)<<32), width=all?T::N*T::N:256*T::N;
            if(!sparse) exact<B,false><<<(n+255)/256,256>>>(first,n,p,out);
            else {
                U head=std::min(n,-first&(width-1)),full=(n-head)/width,tail=n-head-full*width;
                if(head)exact<B,true><<<(head+255)/256,256>>>(first,head,p,out);
                if(full && all)allCarry<<<dim3(full,2),256>>>((first+head)>>14,p,out,lut,map);
                else if(full)lookup<B,32><<<dim3(full,T::N/32),256>>>((first+head)>>(2*B),p,out,lut,map);
                if(tail)exact<B,true><<<(tail+255)/256,256>>>(first+n-tail,tail,p,out);
            }
            CK(cudaGetLastError()); first+=n;
        }
    }
    template<int B> void search(U first,U count){
        CK(cudaMemset(out,0,sizeof(Out)));startTiming();launch<B>(first,count);endTiming();
        Out host;CK(cudaMemcpy(&host,out,sizeof(host),cudaMemcpyDeviceToHost));
        if(host.n>32){search<B>(first,count/2);search<B>(first+count/2,count-count/2);}
        else{std::sort(host.hit,host.hit+host.n);for(U i=0;i<host.n;i++)printf("seed %llu\n",(unsigned long long)host.hit[i]);}
    }
};
U number(const char* s){char* end; auto n=std::strtoull(s,&end,0);if(end==s||*end)throw std::runtime_error("invalid integer");return n;}
Params params(U d,U x,U z){
    int f=(x|z)?std::min(64,5+__builtin_ctzll(x|z)):64;
    return {d,(d^((x+z)<<4))&mask(f),x,z,f};
}
template<int B> void scan(Runner& r,U first,U count){
    using T=Tile<B>;
    if(r.p.x==5 && r.p.z==7){
        W n=T::H*T::stride;CK(cudaMalloc(&r.lut,U(n)*sizeof(U)));
        CK(cudaMalloc(&r.map,(r.all?8:4)*T::N*T::N*sizeof(W)));
        r.startTiming();
        if(r.all)allDirectory<<<8*128*128/256,256>>>(r.map);
        else directory<B><<<(4*T::N*T::N+255)/256,256>>>(r.map);
        corrections<B><<<(n+255)/256,256>>>(r.lut);CK(cudaGetLastError());r.endTiming();r.setup=r.milliseconds;
    }
    int resident;
    if(r.all) {CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,allCarry,256,0));}
    else {CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,lookup<B,32>,256,0));}
    fprintf(stderr,"digit %d resident blocks %d warps %d\n",B,resident,resident*8);
    r.search<B>(first,count);if(r.lut){CK(cudaFree(r.lut));CK(cudaFree(r.map));}
}
#ifndef JOIN_LIBRARY
int main(int argc,char** argv) try{
    if(argc!=7){fprintf(stderr,"solver_v3 DEC X Z FIRST COUNT DIGIT(5/6/7/8/70)\n");return 2;}
    auto p=params(number(argv[1]),number(argv[2]),number(argv[3]));
    U first=number(argv[4]),count=number(argv[5]),total=U(1)<<(64-p.f);
    if(first>total||count>total-first)throw std::runtime_error("interval exceeds lane");
    Runner r{p,nullptr,nullptr,nullptr};CK(cudaMalloc(&r.out,sizeof(Out)));
    CK(cudaEventCreate(&r.begin));CK(cudaEventCreate(&r.end));
    switch(number(argv[6])){case 70:r.all=true;scan<7>(r,first,count);break;case 5:scan<5>(r,first,count);break;case 6:scan<6>(r,first,count);break;
        case 7:scan<7>(r,first,count);break;case 8:scan<8>(r,first,count);break;default:throw std::runtime_error("bad digit");}
    printf("setup_ms %.6f\nms %.6f\n",r.setup,r.milliseconds);
    CK(cudaEventDestroy(r.begin));CK(cudaEventDestroy(r.end));CK(cudaFree(r.out));return 0;
}catch(std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}

#endif
