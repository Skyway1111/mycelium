template<int B,int Lookup,int M,int Unroll,int Block>
__global__ __launch_bounds__(Block) void diagonal(U tileBase,Params cfg,Output* out) {
    using T=Geometry<B>;
    constexpr int N=T::N;
    __shared__ uint4 anchors[4][Block];
    __shared__ U products[Lookup?T::TOP+1:1];
    W lane=threadIdx.x&(N-1),group=threadIdx.x-lane;
    U base=T::outside(tileBase+U(blockIdx.x)*(Block/N)+group/N,cfg);
    U tr=base+G;
    for(int i=threadIdx.x;Lookup && i<=T::TOP;i+=Block) products[i]=(M2*i)<<T::S;
    Anchor a=anchor<B>(base,lane);
    a.top+=W(M1)*W(base>>T::J);
    a.z+=U(a.top)*M2<<T::J;
    #pragma unroll
    for(W c=0;c<2;c++) {
        U pivot=(tr&~(T::FIELD<<T::M))+(U(c)<<(T::M+B));
        #pragma unroll
        for(W d=0;d<2;d++) {
            U outside=(pivot&~(T::FIELD<<T::J))+(U(d)<<(T::J+B));
            Anchor h=anchor<B>(outside,lane);
            h.top+=W(M1)*W(pivot>>T::J);
            h.z+=U(h.top)*M2<<T::J;
            anchors[2*c+d][threadIdx.x]=make_uint4(W(h.z),W(h.z>>32),h.top,h.mid);
        }
    }
    __syncthreads();
    W p0=W(tr>>T::M)&(N-1);
    W q0=W(tr>>T::J)&(N-1),q1=W((tr+(U(1)<<(T::M+B)))>>T::J)&(N-1);
    constexpr int groupSize=N<32?N:32;
    for(int g=0;g<N;g+=groupSize) {
        W hits=0;
        #pragma unroll Unroll
        for(int bit=0;bit<groupSize;bit++) {
            W q=g+bit,p=q^lane,ps=p+p0,c=ps>>B,qs=q+(c?q1:q0);
            auto h=anchors[2*c+(qs>>B)][group+((ps^qs)&(N-1))];
            W zaIndex=(a.mid^(a.top+q*W(M1)))&T::TOP;
            W zbIndex=(h.w^(h.z+q*W(M1)))&T::TOP;
            U common=U(q)*(M1*M2<<T::J);
            auto combine=[&](U value,W i){
                constexpr U mul=M2<<T::S;
                if constexpr(Lookup) return value+products[i]+common;
                U wide=value+U(i)*W(mul);
                return wide+((U(i*W(mul>>32)+W(common>>32)))<<32);
            };
            U za=combine(a.z,zaIndex),zb=combine(U(h.x)|(U(h.y)<<32),zbIndex);
            U world=(base|(U(p)<<T::M)|(U(q)<<T::J))^X;
            W rhs=W((cfg.dec^world)>>(cfg.f-1+(M<35?32:0)));
            hits=(hits<<1)|W(screen<M>(za,zb,rhs,cfg));
        }
        while(hits) {
            W q=g+groupSize-__ffs(hits);
            verify((base|(U(q^lane)<<T::M)|(U(q)<<T::J))^X,cfg,out);
            hits&=hits-1;
        }
    }
}
