// Compact tile ordinal: raw P in the bottom B bits, raw Q next, and the
// remaining world-prefix bits packed in numerical order above them.
template<int B> struct Geometry {
    static constexpr int N=1<<B,J=60-B,M=30-B,S=J-27,WID=B+4,TOP=(1<<WID)-1;
    static constexpr U FIELD=N-1, HOLES=(FIELD<<J)|(FIELD<<M);
    H static U outside(U tile,Params p) {
        U packed=(tile<<p.f)|p.residue;
        U lower=packed&mask(M);
        U middle=(packed& (mask(J-B)^mask(M)))<<B;
        U upper=(packed&~mask(J-B))<<(2*B);
        return (lower|middle|upper)^(X&~HOLES);
    }
    H static U seed(U ordinal,Params p) {
        return (outside(ordinal>>(2*B),p)|((ordinal&FIELD)<<M)|(((ordinal>>B)&FIELD)<<J))^X;
    }
    H static U rank(U world,Params p) {
        U u=world^X;
        U pack=(world&mask(M))|((world&(mask(J)^mask(M+B)))>>B)|((world&~mask(J+B))>>(2*B));
        return (((pack>>p.f)<<(2*B))|(((u>>J)&FIELD)<<B)|((u>>M)&FIELD));
    }
};
struct Anchor { U z; W top,mid; };
template<int B> D Anchor anchor(U outside,W key) {
    using T=Geometry<B>;
    U v=((outside^(outside>>30))&mask(T::J)&~(T::FIELD<<T::M))|(U(key)<<T::M);
    U y=v*M1, yl=y&mask(T::J);
    U base=(yl^(yl>>27))&~(U(T::TOP)<<T::S);
    return {base*M2,W(y>>T::J),W(yl>>T::S)&T::TOP};
}
template<int B,int Lookup,class Word> D U emit(Anchor a,W delta,const Word* table) {
    using T=Geometry<B>;
    W t=(a.top+delta)&T::TOP, i=a.mid^t;
    U adjust=0;
    if constexpr(Lookup==3) return a.z+(table[t]<<27)+table[i];
    else if constexpr(Lookup==4) adjust=table[i^(i>>4)];
    else if constexpr(Lookup==1) adjust=table[i];
    else if constexpr(Lookup==2) adjust=(U(W(table[i]))<<32)|W(i*W(M2<<T::S));
    else {
        constexpr U c=M2<<T::S;
        U wide=U(i)*W(c)+a.z;
        W hi=W(wide>>32)+i*W(c>>32)+t*W((M2<<T::J)>>32);
        return (U(hi)<<32)|W(wide);
    }
    return a.z+adjust+(U(t*W((M2<<T::J)>>32))<<32);
}
template<int B> __global__ void edges(U begin,U count,Params p,Output* out) {
    U i=U(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count) verify(Geometry<B>::seed(begin+i,p),p,out);
}
// A subgroup owns a complete square. Its lanes keep the untranslated anchor
// in registers. The translated row is selected by the two exact carry bits.
template<int B,int Lookup,int Mode,int Unroll,int Block,bool Audit=false>
__global__ __launch_bounds__(Block) void square(U tileBase,Params cfg,Output* out) {
    using T=Geometry<B>;
    constexpr int N=T::N;
    using Word=std::conditional_t<Lookup==2,W,U>;
    __shared__ Word table[Lookup ? T::TOP+1:1];
    __shared__ W zlo[4][Block],zhi[4][Block],digits[4][Block];
    unsigned lane=threadIdx.x&(N-1), group=threadIdx.x-lane;
    U ti=tileBase+U(blockIdx.x)*(Block/N)+group/N;
    U base=T::outside(ti,cfg), tr=base+G;
    for(int i=threadIdx.x;Lookup && i<=T::TOP;i+=Block) {
        U value=(M2*W(i))<<T::S;
        table[Lookup==4?i^(i>>4):i]=Lookup==2?value>>32:value;
    }
    Anchor a=anchor<B>(base,lane);
    #pragma unroll
    for(W c=0;c<2;c++) {
        U pivot=(tr&~(T::FIELD<<T::M))+(U(c)<<(T::M+B));
        #pragma unroll
        for(W d=0;d<2;d++) {
            U translated=(pivot&~(T::FIELD<<T::J))+(U(d)<<(T::J+B));
            Anchor h=anchor<B>(translated,lane);
            W k=2*c+d;
            zlo[k][threadIdx.x]=W(h.z); zhi[k][threadIdx.x]=W(h.z>>32);
            digits[k][threadIdx.x]=h.top|(h.mid<<T::WID);
        }
    }
    __syncthreads();
    W po=W(tr>>T::M)&(N-1);
    U pivot0=tr&~(T::FIELD<<T::M);
    U pivot1=pivot0+(U(1)<<(T::M+B));
    W top0=W(base>>T::J),topA=W(pivot0>>T::J),topB=W(pivot1>>T::J);
    constexpr int groupSize=N<32?N:32;
    for(int firstQ=0;firstQ<N;firstQ+=groupSize) {
        W hits=0;
        #pragma unroll Unroll
        for(int bit=0;bit<groupSize;bit++) {
            W q=firstQ+bit,p=q^lane;
            W ps=p+po, c=ps>>B, ht=c?topB:topA, qs=q+(ht&(N-1));
            W k=2*c+(qs>>B), slot=group+((qs^ps)&(N-1));
            W code=digits[k][slot];
            Anchor h{(U(zhi[k][slot])<<32)|zlo[k][slot],code&T::TOP,code>>T::WID};
            U za=emit<B,Lookup>(a,(q+top0)*W(M1),table);
            U zb=emit<B,Lookup>(h,(q+ht)*W(M1),table);
            U world=(base|(U(p)<<T::M)|(U(q)<<T::J))^X;
            constexpr bool high=Mode>=29 && Mode<=34;
            W target=W((world^cfg.dec)>>(cfg.f-1+(high?32:0)));
            if constexpr(Audit) {
#ifdef TILE_AUDIT
                auditSquare<B,Mode>(world,ti,za,zb,cfg,out);
#endif
            } else hits=(hits<<1)|W(screen<Mode>(za,zb,target,cfg));
        }
        while(hits) {
            W q=firstQ+groupSize-1-(__ffs(hits)-1);
            U world=(base|(U(q^lane)<<T::M)|(U(q)<<T::J))^X;
            verify(world,cfg,out);
            hits&=hits-1;
        }
    }
}
#include "diagonal.inc"
#define SPARSE_BOUNDS __launch_bounds__(Block)
#define SPARSE_NAME sparse
#include "sparse.inc"
#undef SPARSE_BOUNDS
#undef SPARSE_NAME
#define SPARSE_BOUNDS __launch_bounds__(Block,6)
#define SPARSE_NAME sparseFull
#include "sparse.inc"
#undef SPARSE_BOUNDS
#undef SPARSE_NAME
template<int B,int Lookup,int Mode,int Unroll,int Block,int Packed=0>
void squareRange(U start,U n,Params p,Output* out) {
    using T=Geometry<B>;
    if(p.f>T::M) throw std::runtime_error("digit overlaps fixed residue");
    constexpr U width=Block*T::N;
    U head=std::min(n,(-start)&(width-1));
    if(head) edges<B><<<(head+255)/256,256>>>(start,head,p,out);
    n-=head; start+=head;
    if(n>=width) {
        if constexpr(Packed==3) {
            if(p.f+47<T::J) sparseFull<B,Mode,Unroll,Block,true><<<n/width,Block>>>(start>>(2*B),p,out);
            else sparseFull<B,Mode,Unroll,Block,false><<<n/width,Block>>>(start>>(2*B),p,out);
        } else if constexpr(Packed==2) {
            if((Mode==22 || Mode==23)?p.f+16<T::M:(Mode!=32 && p.f+47<T::J)) sparse<B,Mode,Unroll,Block,true><<<n/width,Block>>>(start>>(2*B),p,out);
            else sparse<B,Mode,Unroll,Block,false><<<n/width,Block>>>(start>>(2*B),p,out);
        } else if constexpr(Packed) diagonal<B,Lookup,Mode,Unroll,Block><<<n/width,Block>>>(start>>(2*B),p,out);
        else square<B,Lookup,Mode,Unroll,Block><<<n/width,Block>>>(start>>(2*B),p,out);
    }
    U tail=n%width;
    if(tail) edges<B><<<(tail+255)/256,256>>>(start+n-tail,tail,p,out);
}
