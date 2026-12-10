#include <cuda_runtime.h>
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

using U = uint64_t;
using W = uint32_t;
constexpr U G=0x9E3779B97F4A7C15ull, X=0x6A09E667F3BCC909ull;
constexpr U M1=0xBF58476D1CE4E5B9ull, M2=0x94D049BB133111EBull;
#define D __device__ __forceinline__
#define H __host__ __device__ __forceinline__
#define CK(expr) do { cudaError_t e=(expr); if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); } while(0)
H U mask(int n) { return n==64 ? ~U(0) : (U(1)<<n)-1; }
struct Params {
    U dec, residue;
    W x,z, ax,az, earlyMask,negBias,span,fx,fz,unit;
    int f;
};
struct Output { unsigned long long count; U hits[32]; };
H U first(U u) { return (u ^ (u>>30))*M1; }
H U finish(U p) { p=(p ^ (p>>27))*M2; return p ^ (p>>31); }
H U rot(U x, int n) { return (x<<n)|(x>>(64-n)); }
struct State { U l,h; };
H State step(State s) {
    U t=s.l^s.h;
    return {rot(s.l,49)^t^(t<<21),rot(t,28)};
}
H W upper(State s) { return (rot(s.l+s.h,17)+s.l)>>32; }
H U nextlong(W high, W low) {
    return ((U(high)<<32) + U(int64_t(int32_t(low)))) | 1;
}
H U forward(U seed, Params p) {
    U u=seed^X; State s{finish(first(u)),finish(first(u+G))};
    W a=upper(s); s=step(s); W b=upper(s); s=step(s);
    W c=upper(s); s=step(s); W d=upper(s);
    return (U(int64_t(int32_t(p.x)))*16*nextlong(a,b) +
            U(int64_t(int32_t(p.z)))*16*nextlong(c,d)) ^ seed;
}
D void verify(U seed, Params p, Output* out) {
    if(forward(seed,p)==p.dec) {
        auto i=atomicAdd(&out->count,1ull);
        if(i<32) out->hits[i]=seed;
    }
}
D W partial(State s) { return W(s.l)+W(s.h)+W(s.l>>17); }
D W xor3(W a,W b,W c) {
    W r; asm("lop3.b32 %0,%1,%2,%3,0x96;" : "=r"(r) : "r"(a),"r"(b),"r"(c)); return r;
}
D State fusedStep(State s) {
    U t=s.l^s.h, r=rot(s.l,49), v=t<<21;
    return {(U(xor3(r>>32,t>>32,v>>32))<<32)|xor3(r,t,v),rot(t,28)};
}
D W nextPartial(State s) {
    U t=s.l^s.h;
    W l=xor3(W(rot(s.l,49)),W(t),W(t)<<21);
    W middle=xor3(W(s.l>>32),W(t>>17),W(t)<<4);
    return l+W(rot(t,28))+middle;
}
D U narrowMix(U p) {
    U v=p^(p>>27);
    W l=W(v),h=W(v>>32);
    W high=__umulhi(l,W(M2))+l*W(M2>>32)+h*W(M2);
    U product=(U(high)<<32)|W(l*W(M2));
    return product^(product>>31);
}
template<int Mode>
D bool test(U p0,U p1,W target,W limit,Params p) {
    State init{finish(p0),finish(p1)};
    if constexpr(Mode==20) init={narrowMix(p0),narrowMix(p1)};
    if constexpr(Mode==21) {
        U z0=(p0^(p0>>27))*M2,z1=(p1^(p1>>27))*M2,zt=z0^z1;
        U l=z0^(z0>>31), t=zt^(zt>>31);
        asm("" : "+l"(t),"+l"(l));
        init={l,t^l};
    }
    State a = (Mode==2 || Mode>=7) ? fusedStep(init) : step(init);
    if constexpr(Mode==22 || Mode==23) {
        W want=(target-p.ax-p.az)*p.unit<<15;
        W approx=Mode==22 ? partial(a) : nextPartial(fusedStep(a));
        return ((approx-want+1)&p.span)<=65536;
    }
    if constexpr(Mode>=19 && Mode<=21) {
        W ap=partial(a);
        W bp=nextPartial(fusedStep(a));
        W adjusted=(target-p.ax-p.az)<<15;
        W diff=ap*p.fx+bp*p.fz-adjusted*p.unit+p.negBias;
        return (diff&((limit<<15)|32767))<=p.span;
    }
    if constexpr(Mode==15) return !(((upper(a)>>1)*p.ax-((target-p.ax)>>1))&(limit>>1));
    if constexpr(Mode==17) {
        W av=upper(a)|1;
        if(((av*p.ax + p.az - target)&p.earlyMask&limit)!=0) return false;
    }
    if constexpr(Mode==3) {
        W av=upper(a)|1;
        if(((av*p.ax + p.az - target)&p.earlyMask)!=0) return false;
    }
    if constexpr(Mode==4) return (((upper(a)|1)*p.ax-target)&limit)==0;
    State b = (Mode==2 || Mode>=7) ? fusedStep(fusedStep(a)) : step(step(a));
    if constexpr(Mode==16) return !(((upper(b)>>1)*p.az-((target-p.az)>>1))&(limit>>1));
    if constexpr(Mode==18) {
        W bv=upper(b)|1;
        if(((bv*p.az + p.ax - target)&p.earlyMask&limit)!=0) return false;
    }
    if constexpr(Mode==5) return (((upper(b)|1)*p.az-target)&limit)==0;
    if constexpr(Mode==6) {
        W bv=upper(b)|1;
        if(((bv*p.az + p.ax - target)&p.earlyMask)!=0) return false;
    }
    if constexpr(Mode==7 || Mode==8) {
        W ap=partial(a),bp=partial(b);
        W adjusted=(target-p.ax-p.az)>>1;
        if constexpr(Mode==8) {
            W packed=__byte_perm(ap,bp,0x7632);
            W coeff=(p.ax&255)|((p.az&255)<<8);
            W diff=__dp2a_lo(packed,coeff,0u)-adjusted;
            return !(diff&255) || (ap&65535)==65535 || (bp&65535)==65535;
        }
        W diff=(ap>>16)*p.ax+(bp>>16)*p.az-adjusted;
        return !(diff&(limit>>1)) || (ap&65535)==65535 || (bp&65535)==65535;
    } else if constexpr(Mode==12 || Mode==17 || Mode==18) {
        W adjusted=(target-p.ax-p.az)>>1;
        return !(((upper(a)>>1)*p.ax+(upper(b)>>1)*p.az-adjusted)&(limit>>1));
    } else if constexpr(Mode==9 || Mode==10 || Mode==11 || Mode==13) {
        W ap=partial(a),bp=partial(b);
        if constexpr(Mode==11 || Mode==13) {
            ap=W(a.l)+W(a.h)+(W(a.l>>32)<<15);
            bp=W(b.l)+W(b.h)+(W(b.l>>32)<<15);
        }
        W adjusted=(target-p.ax-p.az)<<15;
        W diff;
        if constexpr(Mode==13) diff=ap*p.fx+bp*p.fz-adjusted*p.unit+p.negBias;
        else diff=ap*p.ax+bp*p.az-adjusted+p.negBias;
        return (diff&((limit<<15)|32767))<=p.span;
    } else if constexpr(Mode==1 || Mode==2) {
        W ap=partial(a),bp=partial(b);
        W av=(ap>>15)|1,bv=(bp>>15)|1;
        return !(((av*p.ax+bv*p.az)^target)&limit) ||
               ((ap&65535)==65535) || ((bp&65535)==65535);
    } else {
        return !((((upper(a)|1)*p.ax+(upper(b)|1)*p.az)^target)&limit);
    }
}
template<int Mode,int N>
__global__ void linear(U base,U n,Params p,Output* out) {
    U i=U(blockIdx.x)*blockDim.x*N+threadIdx.x;
    #pragma unroll
    for(int j=0;j<N;j++,i+=blockDim.x) {
        if(i<n) {
            U w=((base+i)<<p.f)|p.residue;
            U u=w^X;
            W limit=Mode==1 || Mode==2 ? 131071u : ~0u;
            if(test<Mode>(first(u),first(u+G),W((w^p.dec)>>(p.f-1)),limit,p)) verify(w,p,out);
        }
    }
}
// A block covers B columns of a wider tile. Each thread reuses the two
// low-fragment products for R rows. The B-side table includes the carry row.
template<int R,int C,int Mode,int Unroll,int Enhance=0,int Bounds=256,int Group=0>
__global__ __launch_bounds__(Bounds) void tiled(U base,Params p,Output* out) {
    __shared__ U brows[(Enhance==3 || Enhance==5) ? 2*R : R+1];
    int cut=p.f+C;
    U lowmask=mask(cut);
    U blockcol=U(blockIdx.x)*blockDim.x;
    U tilePrefix=base+((blockcol>>C)*(U(R)<<C));
    U tile=((tilePrefix<<p.f)^X) & ~mask(cut+__builtin_ctz(R));
    U low=(((blockcol & mask(C))+threadIdx.x)<<p.f) | ((p.residue^X)&mask(p.f));
    U bstart=(tile+G)&~lowmask, bLow=(low+(G&lowmask))&lowmask;
    int c=(low+(G&lowmask))>>cut;
    U aShift=tile>>30, bShift=bstart>>30;
    bool crossing=((bstart+(U(R)<<cut))>>30 != bShift);
    bool common=((bShift^(bShift+1))&lowmask)<=mask(p.f);
    if((!Enhance || (Enhance>=4 && !common)) && crossing) {
        // Only the matrix crossing this 30-bit boundary takes this path.
        for(int j=0;j<R;j++) {
            U u=tile+(U(j)<<cut)+low, w=u^X;
            if(test<Mode>(first(u),first(u+G),W((w^p.dec)>>(p.f-1)),Enhance>=2?131071:mask(C+1),p)) verify(w,p,out);
        }
        return;
    }
    int perm=(aShift>>cut)&(R-1);
    W last=W((mask(30)-(bstart&mask(30)))>>cut);
    U fixedLow=(((p.residue^X)&mask(p.f))+G)&mask(p.f);
    U corr=(((fixedLow^(bShift+1))&lowmask)-((fixedLow^bShift)&lowmask))*M1;
    if constexpr(Enhance==3 || Enhance==5) {
        for(unsigned i=threadIdx.x;i<2*R;i+=blockDim.x) {
            unsigned j=((i&(R-1))^perm)+(i/R);
            U row=bstart+(U(j)<<cut);
            brows[i]=((row^(row>>30))&~lowmask)*M1+(common && j>last ? corr : 0);
        }
    } else for(unsigned j=threadIdx.x;j<=R;j+=blockDim.x) {
        U row=bstart+(U(j)<<cut);
        brows[j]=((row^(Enhance ? row>>30 : bShift))&~lowmask)*M1+(Enhance==4 && j>last ? corr : 0);
    }
    __syncthreads();
    U pa=first(tile+(U(perm)<<cut)+low);
    U lowProduct=((bLow^bShift)&lowmask)*M1;
    U lowNext=((bLow^(bShift+1))&lowmask)*M1;
    if constexpr(Enhance) { asm("" : "+l"(lowProduct),"+l"(lowNext)); }
    U inc=M1<<cut;
    W target=W((low^X^p.dec)>>(p.f-1));
    W fullTarget=W(((tile+low)^X^p.dec)>>(p.f-1));
    if constexpr(Group) {
        for(int group=0;group<R;group+=Group) {
            W hits=0;
            #pragma unroll Unroll
            for(int bit=0;bit<Group;bit++,pa+=inc) {
                int j=(group+bit)^perm;
                U pb;
                if constexpr(Enhance==5) pb=brows[c*R+group+bit]+lowProduct;
                else if constexpr(Enhance==4) pb=brows[j+c]+lowProduct;
                else if constexpr(Enhance==3) {
                    pb=brows[c*R+group+bit]+(!common && W(j+c)>last ? lowNext : lowProduct);
                } else pb=brows[j+c]+(W(j+c)>last ? lowNext : lowProduct);
                W rhs=fullTarget^(W(j)<<(C+1));
                bool pass=test<Mode>(pa,pb,rhs,131071,p);
                hits=(hits<<1)|W(pass);
            }
            while(hits) {
                unsigned bit=__ffs(hits)-1;
                unsigned j=(group+Group-1-bit)^perm;
                verify((tile+(U(j)<<cut)+low)^X,p,out);
                hits&=hits-1;
            }
        }
    } else {
    #pragma unroll Unroll
    for(int i=0;i<R;i++,pa+=inc) {
        int j=i^perm;
        U pb=brows[j+c]+((Enhance && W(j+c)>last) ? lowNext : lowProduct);
        W rhs=(Enhance>=2 ? fullTarget^(W(j)<<(C+1)) : target);
        if(test<Mode>(pa,pb,rhs,Enhance>=2 ? 131071 : mask(C+1),p)) verify((tile+(U(j)<<cut)+low)^X,p,out);
    }
    }
}

U number(const char* s) {
    bool neg=*s=='-';
    if(neg) ++s;
    std::string str(s);
    int base=10;
    if(str.size()>2 && str[0]=='0' && (str[1]=='x' || str[1]=='X')) { s+=2; base=16; }
    U v; auto end=s+std::char_traits<char>::length(s); auto r=std::from_chars(s,end,v,base);
    if(r.ec!=std::errc() || r.ptr!=end) throw std::runtime_error("invalid integer");
    return neg ? -v : v;
}
int val(W n) {return n?__builtin_ctz(n):64;}
Params params(U dec,int64_t x,int64_t z) {
    if(std::abs(double(x))>1875000 || std::abs(double(z))>1875000) throw std::runtime_error("coordinate outside bounty bounds");
    int vx=val(x),vz=val(z),m=std::min(vx,vz),f=std::min(64,5+m);
    Params p{dec,(dec^((U(x)+U(z))<<4))&mask(f),W(x),W(z),0,0,0,0,0,0,0,1,f};
    if(m<64) { p.ax=W(x>>m); p.az=W(z>>m); p.earlyMask=W(mask(std::min(32,1+std::abs(vx-vz)))); }
    int64_t ax=int32_t(p.ax),az=int32_t(p.az);
    int64_t neg=std::min<int64_t>(ax,0)+std::min<int64_t>(az,0);
    int64_t pos=std::max<int64_t>(ax,0)+std::max<int64_t>(az,0);
    p.negBias=W(pos-65535*neg);
    p.span=W(std::min<int64_t>(UINT32_MAX,(pos-neg)*65536));
    return p;
}

struct Runner {
    Params p; int block; std::string method; Output* out;
    void launch(U start,U n) {
        unsigned grid=(n+block-1)/block;
        #define LIN(name,M,N) if(method==name) { linear<M,N><<<(n+block*N-1)/(block*N),block>>>(start,n,p,out); return; }
        LIN("exact",0,1) LIN("linear2",0,2) LIN("linear4",0,4) LIN("linear8",0,8)
        LIN("partial",1,1) LIN("fused",2,1)
        if(method=="early") {
            if(!p.z) linear<4,1><<<grid,block>>>(start,n,p,out);
            else if(!p.x) linear<5,1><<<grid,block>>>(start,n,p,out);
            else if(val(p.x)<val(p.z)) linear<3,1><<<grid,block>>>(start,n,p,out);
            else linear<6,1><<<grid,block>>>(start,n,p,out);
            return;
        }
        #define TILEGROUP(name,R,C,M,N,E,B,G) if(method==name) { \
            constexpr U width=U(R)<<C; \
            U head=std::min(n,(-start)&(width-1)); \
            if(p.f+C+__builtin_ctz(R)>30 || block>B || ((1<<C)%block)) head=n; \
            if(head) linear<0,1><<<(head+block-1)/block,block>>>(start,head,p,out); \
            start+=head; n-=head; U tiles=n/width; \
            if(tiles) tiled<R,C,M,N,E,B,G><<<tiles*(1<<C)/block,block>>>(start,p,out); \
            U tail=n%width; \
            if(tail) linear<0,1><<<(tail+block-1)/block,block>>>(start+n-tail,tail,p,out); \
            return; }
#define TILEOPT(name,R,C,M,N,E) TILEGROUP(name,R,C,M,N,E,256,0)
#define TILE(name,R,C,M,N) TILEOPT(name,R,C,M,N,0)
#include "variants.inc"
        throw std::runtime_error("unknown method");
    }
    void range(U begin,U n) {
        // Each elementary range fits both the GPU grid and the atomic counter.
        for(U i=0;i<n;) {
            U batch=std::min(n-i,U(1)<<32);
            launch(begin+i,batch);
            CK(cudaGetLastError());
            i+=batch;
        }
    }
};
void configure(Params& p,const std::string& method) {
    if(method.rfind("rough",0)==0 || (method.rfind("mask",0)==0 && method!="maskQ" && method!="maskTabQ")) {
        int ax=int32_t(p.ax),az=int32_t(p.az);
        int pos=std::max(ax,0)+std::max(az,0), neg=std::min(ax,0)+std::min(az,0);
        p.negBias+=W(pos)*32767;
        p.span=W(std::min<int64_t>(UINT32_MAX,int64_t(pos-neg)*98303));
    }
    if((method=="xs" && p.z) || (method=="zs" && p.x)
       || (method=="xearly" && val(p.x)>val(p.z)) || (method=="zearly" && val(p.z)>val(p.x)))
        throw std::runtime_error("method incompatible with coordinate valuations");
    if(method=="axgate" || method=="azgate" || method=="axwide" || method=="azwide") {
        bool x=method[1]=='x';
        int gap=(val(p.z)-val(p.x))*(x?1:-1);
        if(gap<1) throw std::runtime_error("axis gate needs a smaller valuation");
        W odd=x?p.ax:p.az;
        W inv=odd;
        for(int i=0;i<5;i++) inv*=2-odd*inv;
        p.unit=inv;
        p.span=W(mask(16+std::min(16,gap)));
    }
    if(method.rfind("compact",0)==0 || method.rfind("fold",0)==0) {
        int best=INT32_MAX;
        for(W d=1;d<65536;d+=2) {
            int x=int16_t(p.ax*d), z=int16_t(p.az*d);
            int score=std::abs(x)+std::abs(z);
            if(score<best) {
                best=score; p.fx=x; p.fz=z; p.unit=d;
                int pos=std::max(x,0)+std::max(z,0),neg=std::min(x,0)+std::min(z,0);
                int err=method.rfind("compact",0)==0?32768:1;
                p.negBias=W(pos)*err-W(neg)*65535;
                p.span=W(std::min<int64_t>(UINT32_MAX,int64_t(best)*(65535+err)));
            }
        }
    }
}
std::string selectMethod(Params p) {
    int gap=val(p.z)-val(p.x);
    if(p.f<=11 && (gap>=5 || gap<=-8)) {
        std::string axis=gap>0 ? "ax" : "az";
        return axis+(p.f<=6 ? "wide" : "gate");
    }
    if(p.f<=6) return "compact";
    if(p.f<=11) return "foldFlex";
    if(p.f<=12) return "foldMid";
    if(p.f<=17) return "foldSmall";
    return "early";
}
int main(int argc,char** argv) try {
    if(argc<4 || argc>8) {
        fprintf(stderr,"solver DEC CX CZ [FIRST_PREFIX [PREFIX_COUNT [METHOD [BLOCK]]]]\n");
        return 2;
    }
    Params p=params(number(argv[1]),int64_t(number(argv[2])),int64_t(number(argv[3])));
    U total=p.f==64 ? 1 : U(1)<<(64-p.f);
    U begin=argc>=5?number(argv[4]):0;
    if(begin>total) throw std::runtime_error("start out of bounds");
    U n=argc>=6?number(argv[5]):total-begin;
    if(n>total-begin) throw std::runtime_error("count out of bounds");
    std::string method=argc>=7?argv[6]:"auto";
    bool automatic=method=="auto";
    if(automatic) method=selectMethod(p);
    int block=argc>=8?int(number(argv[7])):(method=="compact"?256:128);
    if(block<32 || block>1024 || block%32) throw std::runtime_error("bad block size");
    if(!n) { puts("none\nms 0"); return 0; }
    if(p.f==64) { printf("seed %llu\n",(unsigned long long)p.dec); puts("ms 0"); return 0; }
    configure(p,method);
    if(automatic && (method=="compact" || method.rfind("fold",0)==0)
       && std::abs(int32_t(p.fx))+std::abs(int32_t(p.fz))>768) {
        method=p.f<=6 ? "maskQ" : (p.f<=11 ? "qflex" : "early");
    }
    Output* out; CK(cudaMalloc(&out,sizeof(Output)));
    Runner run{p,block,method,out};
    CK(cudaMemset(out,0,sizeof(Output)));
    run.range(begin,std::min(n,U(1)<<22)); CK(cudaDeviceSynchronize());
    cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    double ms=0;
    bool found=false;
    auto slice=[&](auto&& self,U firstPrefix,U count)->void {
        CK(cudaMemset(out,0,sizeof(Output))); CK(cudaEventRecord(a)); run.range(firstPrefix,count);
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float dt; CK(cudaEventElapsedTime(&dt,a,b)); ms+=dt;
        Output result; CK(cudaMemcpy(&result,out,sizeof(Output),cudaMemcpyDeviceToHost));
        if(result.count>32) {
            U half=count/2; self(self,firstPrefix,half); self(self,firstPrefix+half,count-half);
        } else if(result.count) {
            found=true;
            for(unsigned i=0;i<result.count;i++) printf("seed %llu\n",(unsigned long long)result.hits[i]);
            fflush(stdout);
        }
    };
    // Limit latency between result readbacks during a full-domain scan.
    for(U done=0;done<n;) { U part=std::min(n-done,U(1)<<36); slice(slice,begin+done,part); done+=part; }
    if(!found) puts("none");
    printf("ms %.6f\n",ms);
    CK(cudaFree(out)); CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); return 0;
} catch(const std::exception& e) { fprintf(stderr,"%s\n",e.what()); return 1; }
