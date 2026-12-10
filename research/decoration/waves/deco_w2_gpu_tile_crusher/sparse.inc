// Below bit 30, G is close to the next multiple of 2^30. Share one carry
// class and check the short prefix of exceptional P rows separately.
template<int B,int Mode,int Unroll,int Block,bool FixedTarget,bool Audit=false>
__global__ SPARSE_BOUNDS void SPARSE_NAME(U tileBase,Params cfg,Output* out) {
    using T=Geometry<B>;
    constexpr int N=T::N,GROUP=N<32?N:32;
    static_assert(B<=8 && Block>=N);
    __shared__ uint4 anchorRows[2][Block];
    constexpr bool gate=Mode==22 || Mode==23;
    int shift=cfg.f-1+targetShift<Mode>();
    W lane=threadIdx.x&(N-1),group=threadIdx.x-lane;
    U ti=tileBase+U(blockIdx.x)*(Block/N)+group/N,base=T::outside(ti,cfg);
    U tr=base+G;
    W boundary=(0u-W(tr>>T::M))&(N-1);
    W c=boundary!=0;
    U pivot=(tr&~(T::FIELD<<T::M))+(U(c)<<(T::M+B));
    W q0=W(pivot>>T::J)&(N-1);
    auto prepare=[&](U outside,W top){
        Anchor a=anchor<B>(outside,lane);
        a.top+=W(M1)*top; a.z+=U(a.top)*M2<<T::J;
        return a;
    };
    Anchor a=prepare(base,W(base>>T::J));
    #pragma unroll
    for(W d=0;d<2;d++) {
        U outside=(pivot&~(T::FIELD<<T::J))+(U(d)<<(T::J+B));
        Anchor h=prepare(outside,W(pivot>>T::J));
        anchorRows[d][threadIdx.x]=make_uint4(W(h.z),W(h.z>>32),h.top,h.mid);
    }
    __syncthreads();
    for(W p=0;p<boundary;p++) {
        U w=(base|(U(p)<<T::M)|(U(lane^p)<<T::J))^X;
        if constexpr(Audit) {
#ifdef TILE_AUDIT
            U u=w^X; auditFirst<Mode>(w,first(u),first(u+G),cfg,out);
#endif
        } else {
            U u=w^X;
            if(fromProducts<Mode>(first(u),first(u+G),W((w^cfg.dec)>>shift),cfg)) verify(w,cfg,out);
        }
    }
    W baseTarget=W((base^X^cfg.dec)>>shift);
    for(int g=0;g<N;g+=GROUP) {
        W closest=~0u;
        #pragma unroll Unroll
        for(int bit=0;bit<GROUP;bit++) {
            W q=g+bit, qs=q+q0;
            W slot=group+((((q^lane)-boundary)^qs)&(N-1));
            uint4 h=anchorRows[qs>>B][slot];
            W ia=(a.mid^(a.top+q*W(M1)))&T::TOP;
            W ib=(h.w^(h.z+q*W(M1)))&T::TOP;
            W common=q*W((M1*M2<<T::J)>>32);
            auto combine=[&](U anchorZ,W key){
                constexpr U mul=M2<<T::S;
                return (anchorZ+U(key)*W(mul))+(U(key*W(mul>>32)+common)<<32);
            };
            U za=combine(a.z,ia),zb=combine(U(h.x)|(U(h.y)<<32),ib);
            W target=baseTarget;
            if constexpr(!FixedTarget) {
                U fields=U(q)<<T::J;
                if constexpr(gate) fields|=U(q^lane)<<T::M;
                target^=W(fields>>shift);
            }
            if constexpr(Audit) {
#ifdef TILE_AUDIT
                if((lane^q)>=boundary) {
                    U w=(base|(U(q^lane)<<T::M)|(U(q)<<T::J))^X;
                    W rawTarget=W((w^cfg.dec)>>shift);
                    bool bad=gate ? (((rawTarget-target)<<15)&cfg.span)!=0 : ((rawTarget^target)<<(Mode==32?0:15))!=0;
                    if(bad) atomicAdd(&out->count,1ull);
                    auditSquare<B,Mode>(w,ti,za,zb,cfg,out);
                }
#endif
            } else closest=min(closest,distance<Mode>(za,zb,target,cfg));
        }
        if constexpr(!Audit) {
            W todo=__ballot_sync(~0u,closest<=(gate?65536u:cfg.span));
            while(todo) {
                int src=__ffs(todo)-1;
                W k=__shfl_sync(~0u,lane,src), edge=__shfl_sync(~0u,boundary,src);
                U b=__shfl_sync(~0u,base,src);
                W q=g+(threadIdx.x&31);
                if((threadIdx.x&31)<GROUP && ((k^q)>=edge))
                    verify((b|(U(q^k)<<T::M)|(U(q)<<T::J))^X,cfg,out);
                todo&=todo-1;
            }
        }
    }
}
