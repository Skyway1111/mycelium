template<unsigned B>
__device__ __forceinline__ unsigned phaseBin(unsigned v){
    if constexpr(B==32)return v>>27;
    if constexpr(B==16)return v>>28;
    return __umulhi(v,B);
}
template<int F,int mode> __host__ __device__ constexpr int tunedBins(){
    if constexpr(mode==0)return 32;
    if constexpr(mode==1)return F==2?32:30;
    if constexpr(mode==2)return F==2?16:30;
    return F==2?32:16;
}
template<int F,int mode>
__device__ void tunedBins6(Lifted a,unsigned& packed){
    using P=FastLiftPhase<6,F,3>;constexpr int bins=tunedBins<F,mode>();
    packed|=phaseBin<bins>(P::tag(a)-P::off)<<(F*5);
    if constexpr(F<2)tunedBins6<F+1,mode>(a,packed);
}
template<int F,int mode>
__device__ void tunedMaps6(Lifted a,unsigned(&m)[3]){
    using P=FastLiftPhase<6,F,3>;constexpr int bins=tunedBins<F,mode>();
    constexpr unsigned span=(2ull*P::r*bins+0xffffffffull)>>32;
    unsigned lane=threadIdx.x&31,bin=phaseBin<bins>(P::tag(a)-P::r);
    unsigned p=prefix<bins==16?4:5>(bin);
    unsigned prior=(bins==30)?(lane<=span?lane+(bins-1-span):lane-(span+1)):((lane-1-span)&(bins-1));
    unsigned end=(bins==16?lane&15:lane);
    m[F]=p^__shfl_sync(~0u,p,prior)^unsigned(-int(end<=span));
    if constexpr(F<2)tunedMaps6<F+1,mode>(a,m);
}
