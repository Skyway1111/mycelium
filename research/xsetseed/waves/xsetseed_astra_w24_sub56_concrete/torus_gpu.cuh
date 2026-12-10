template<int K,int E> struct TorusAnchor{
    unsigned v,z,x,m,b,cross,profile;
    __device__ TorusAnchor(U word,U other){
        constexpr int p=64-K;constexpr U top=~0ull<<p;
        U w=word*I2,y=w^(w>>27)^(w>>54);
        v=unsigned(((y&~(top|(top>>27)|(top>>54)))*I1)>>(32+E-K));
        z=unsigned(w>>p);x=unsigned(word>>p);m=unsigned(w>>(p-27));b=m^unsigned(w>>(p-54));
        cross=unsigned(other>>p);profile=unsigned(w>>7)&7;
    }
    template<int F,bool right>__device__ unsigned tag(unsigned s)const{
        constexpr unsigned q=CutPhase<K,F,3,true>::q;
        constexpr U M=1ull<<(64-K),maskE=(1u<<E)-1;
        constexpr unsigned a=unsigned(q*I1)&maskE,
            b0=unsigned(((q*I1<<(64-K-27))+M/2)>>(64-K))&maskE,
            b1=unsigned(((q*I1<<(64-K-54))+M/2)>>(64-K))&maskE;
        unsigned t=z+unsigned(I2)*(s-2*(s&x)),c=a*t+b0*(t^m)+b1*(t^b);
        if constexpr((a^b0^b1)&1)c^=cross&(1u<<(E-1));
        constexpr unsigned off=right?unsigned((q*G)>>(32+E-K)):0;
        return (q*v+(c<<(32-E))-off)>>26;
    }
    template<bool right>__device__ unsigned key(unsigned s)const{
        return (tag<0,right>(s)<<14)|(tag<1,right>(s)<<7)|tag<2,right>(s);
    }
};
template<int K,int E> __global__ __launch_bounds__(128) void spatialTile(
        const Tables* tab,const U* maskTable,Pair org,U tiles,Output* out){
    constexpr unsigned n=1<<K,variants=1<<(E-1);
    __shared__ unsigned lkey[variants][n],hkey[variants][n],lmeta[n],hmeta[n];
    constexpr unsigned guard=(64u<<14)|(64u<<7)|64u,fields=(63u<<14)|(63u<<7)|63u;
    for(U begin=U(blockIdx.x)*32;begin<tiles;begin+=U(gridDim.x)*32){
        Pair batch=start(tab,begin,org);
        for(unsigned ix=0;ix<min(32ull,tiles-begin);ix++){
            Pair base=join(batch,localBase[ix]);
            for(unsigned i=threadIdx.x;i<n;i+=blockDim.x){
                Pair p=tab->p[i],q=tab->q[i];TorusAnchor<K,E> l(base.l^p.l,p.h),h(base.h^q.h,q.l);
                lmeta[i]=(l.cross&(variants-1))|(l.profile<<E);
                hmeta[i]=(h.cross&(variants-1))|(h.profile<<E);
                #pragma unroll
                for(unsigned s=0;s<variants;s++){lkey[s][i]=l.template key<false>(s);hkey[s][i]=h.template key<true>(s);}
            }
            __syncthreads();
            for(unsigned id=threadIdx.x;id<n*n;id+=blockDim.x){
                unsigned i=id&(n-1),j=id>>K,lc=lmeta[i],hc=hmeta[j];
                unsigned v=((hkey[lc&(variants-1)][j]|guard)-lkey[hc&(variants-1)][i])&fields;
                unsigned key=(v&63)|((v>>1)&(63<<6))|((v>>2)&(63<<12));
                unsigned profile=((lc>>E)*8)+(hc>>E);
                if((maskTable[key]>>profile)&1){
                    Pair v=join(join(base,tab->p[i]),tab->q[j]);verify(v.h,v.l,out);
                }
            }
            __syncthreads();
        }
    }
}
