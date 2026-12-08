// A two-bit lift stores a base tag and a sign correction selected by the other shore.
template<int F> struct Phase7 : SecondPhase<7,F,3> {};
template<int K,int F,int N,bool dual> struct CutPhase {
    static constexpr unsigned q=fastFreq<K,F,N>();
    static constexpr int lift=dual?2:1;
    static constexpr U unit=1ull<<(64-K);
    static constexpr unsigned r=unsigned(radius(K,q)>>(32+lift-K))+q+3;
    static constexpr unsigned off=unsigned((q*center)>>(32+lift-K));
    static constexpr unsigned coefficient(int shift) {
        return (((U(q)*I1<<(64-K-shift))+(unit>>1))>>(64-K))&3;
    }
    static constexpr unsigned a=coefficient(0),b=coefficient(27),c=coefficient(54);
    static constexpr unsigned parity=(a&1)|((b&1)<<1)|((c&1)<<2);
    __device__ static unsigned tag(Second x){return x.value*q+((a*x.d0+b*x.d1+c*x.d2)<<30);}
    __device__ static unsigned flip(Second x){return __popc(x.s&parity)&1;}
};
template<int K,int N,int F,int bins>
__device__ void pairMaps(Second x,unsigned (&normal)[N],unsigned (&changed)[N]){
    using P=CutPhase<K,F,N,true>;
    constexpr int b=__builtin_ctz(bins);
    constexpr unsigned span=(U(P::r)*2*bins+(1ull<<32)-1)>>32;
    unsigned lane=threadIdx.x&31;
    unsigned p=prefix<b>(P::tag(x)>>(32-b));
    unsigned m=p^__shfl_sync(~0u,p,(lane-1-span)&(bins-1))^unsigned(-int((lane&(bins-1))<=span));
    unsigned anti=__shfl_sync(~0u,m,lane^(bins/2));
    unsigned s=__ballot_sync(~0u,P::flip(x));
    normal[F]=m;
    changed[F]=m^((m^anti)&s);
    if constexpr(F+1<N)pairMaps<K,N,F+1,bins>(x,normal,changed);
}
template<int K,int N,int F,int bins>
__device__ void pairBins(Second x,unsigned& idx,unsigned& flips){
    using P=CutPhase<K,F,N,true>;
    constexpr int b=__builtin_ctz(bins);
    idx|=((P::tag(x)-P::off+P::r)>>(32-b))<<(F*5);
    flips|=P::flip(x)<<(F*5+b-1);
    if constexpr(F+1<N)pairBins<K,N,F+1,bins>(x,idx,flips);
}

template<int K,int N,int bins,bool dual,int occ>
__global__ __launch_bounds__(256,occ) void registerTile(
    const Tables* __restrict__ tab,const Pair* __restrict__ delta, Pair org,U tiles,Output* out){
    constexpr unsigned pages=1<<(K-5),size=1<<K,area=size*size,batchSize=32;
    unsigned lane=threadIdx.x&31,warp=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    extern __shared__ unsigned sharedQueue[];
    unsigned* queue=sharedQueue+(threadIdx.x/32)*64;
    for(U begin=U(warp)*batchSize;begin<tiles;begin+=U(gridDim.x)*blockDim.x){
        Pair batch=start(tab,begin,org);
        unsigned filled=0,head=0,nt=min(U(batchSize),tiles-begin);
        auto check=[&](unsigned id){
            Pair v=join(join(batch,localBase[id>>(2*K)]),delta[id&(area-1)]);verify(v.h,v.l,out);
        };
        for(unsigned tile=0;tile<nt;tile++){
            Pair base=join(batch,localBase[tile]);
            unsigned packed[pages]{},flips[pages]{},hcross[pages]{};
            #pragma unroll
            for(int j=0;j<pages;j++){
                Pair q=tab->q[j*32+lane];
                if constexpr(dual){
                    auto h=secondCoord<K>(base.h^q.h,q.l);
                    pairBins<K,N,0,bins>(h,packed[j],flips[j]);
                    hcross[j]=h.cross;
                } else fastPackBins<K,N,bins>(liftCoord<K>(base.h^q.h,q.l),packed[j]);
            }
            #pragma unroll
            for(int lp=0;lp<pages;lp++){
                Pair p=tab->p[lp*32+lane];unsigned m[N],variant[N],pc=0;
                if constexpr(dual){
                    auto a=secondCoord<K>(base.l^p.l,p.h);pc=a.cross;
                    pairMaps<K,N,0,bins>(a,m,variant);
                }else fastMaps<K,N,bins,0>(liftCoord<K>(base.l^p.l,p.h),m);
                unsigned bits[pages];
                #pragma unroll
                for(int hp=0;hp<pages;hp++){
                    if constexpr(dual){
                        unsigned pick[N];
                        #pragma unroll
                        for(int f=0;f<N;f++)pick[f]=hcross[hp]?variant[f]:m[f];
                        bits[hp]=matchPacked<N>(packed[hp]^(pc?flips[hp]:0),pick);
                    }else bits[hp]=matchPacked<N>(packed[hp],m);
                }
                // Reuse the full-warp ring for unique lane/column positions. Overlaps are verified explicitly.
                unsigned any=0,dup=0,low=0,high=0;
                #pragma unroll
                for(int hp=0;hp<pages;hp++){
                    dup|=any&bits[hp];any|=bits[hp];
                    if(hp&1)low|=bits[hp];if(hp&2)high|=bits[hp];
                }
                unsigned origin=(tile<<(2*K))|(lane<<K)|(lp*32);
                if(__any_sync(~0u,dup)){
                    #pragma unroll
                    for(int hp=0;hp<pages;hp++)for(unsigned z=bits[hp]&dup;z;z&=z-1)
                        check(origin|(hp*32<<K)|(__ffs(z)-1));
                }
                any^=dup;
                for(unsigned live;(live=__ballot_sync(~0u,any));){
                    if(any){unsigned bit=any&-any,col=__ffs(any)-1;
                        unsigned id=origin|col|(unsigned(bool(low&bit))<<(K+5))|(unsigned(bool(high&bit))<<(K+6));
                        queue[(head+filled+__popc(live&((1u<<lane)-1)))&63]=id;
                        any^=bit;
                    }
                    filled+=__popc(live);__syncwarp();
                    if(filled>=32){check(queue[(head+lane)&63]);head^=32;filled-=32;__syncwarp();}
                }
            }
        }
        if(lane<filled)check(queue[(head+lane)&63]);__syncwarp();
    }
}

__device__ __forceinline__ void binaryMma(unsigned a0,unsigned a1,unsigned a2,unsigned a3,
                                        unsigned b0,unsigned b1,unsigned (&d)[4]){
    asm("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc {%0,%1,%2,%3},"
        "{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
        :"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ unsigned prefixWord(int i){
    if(i<=0)return 0;if(i>=32)return ~0u;return (1u<<i)-1;
}
template<int F,int K,int words>
__device__ void tensorWords(Second x,Second h,unsigned row,unsigned *L,unsigned *R){
    constexpr int N=4,per=words/4,B=32*per,sz=1<<K;
    using P=CutPhase<K,F,N,true>;
    unsigned l=P::tag(x)>>(32-__builtin_ctz(B));
    unsigned t=P::tag(h)-P::off;
    int lo=(t-P::r)>>(32-__builtin_ctz(B)),hi=(t+P::r)>>(32-__builtin_ctz(B));
    #pragma unroll
    for(int j=0;j<per;j++){
        unsigned lw=(l/32==j)?(1u<<(l&31)):0;
        unsigned rw=prefixWord(hi+1-j*32)^prefixWord(lo-j*32)^unsigned(-int(lo>hi));
        if constexpr(U(P::r)*2+(1ull<<(32-__builtin_ctz(B))) >= (1ull<<32))rw=~0u;
        L[(F*per+j)*sz+row]=lw;
        L[(words+F*per+(j^(P::flip(x)?per/2:0)))*sz+row]=lw;
        R[(F*per+j)*sz+row]=rw;
        R[(words+F*per+(j^(P::flip(h)?per/2:0)))*sz+row]=rw;
    }
    if constexpr(F<3)tensorWords<F+1,K,words>(x,h,row,L,R);
}
template<int K> struct StrictAnchor {
    unsigned v,z,x,m,b,cross;
    __device__ StrictAnchor(U word,U other){
        constexpr int p=64-K;constexpr U top=~0ull<<p;
        U w=word*I2,y=w^(w>>27)^(w>>54);
        v=unsigned(((y&~(top|(top>>27)|(top>>54)))*I1)>>(34-K));
        z=unsigned(w>>p);x=unsigned(word>>p);m=unsigned(w>>(p-27));b=m^unsigned(w>>(p-54));
        cross=unsigned(other>>p);
    }
    template<int F>__device__ unsigned tag(unsigned s)const{
        using P=CutPhase<K,F,3,true>;
        unsigned t=z+unsigned(I2)*(s-2*(x&s));
        unsigned c=P::a*t+P::b*(t^m)+P::c*(t^b);
        if constexpr((P::a^P::b^P::c)&1)c^=cross&2;
        return v*P::q+(c<<30);
    }
};
template<int K,int D,int F,bool right>
__device__ void fillAxis(const StrictAnchor<K>& x,unsigned selector,unsigned *words){
    using P=CutPhase<K,F,3,true>;
    constexpr unsigned B=F?D/16:D/8;
    constexpr unsigned off=F==0?0:(F==1?D/8:3*D/16);
    constexpr unsigned span=(2ull*P::r*B+0xffffffffull)>>32;
    unsigned t=x.template tag<F>(selector),bin=(right?t-P::off+P::r:t)>>(32-__builtin_ctz(B));
    if constexpr(!right){words[(off+bin)/32]|=1u<<((off+bin)&31);}
    else{
        unsigned low=(bin-span)&(B-1);
        #pragma unroll
        for(int word=0;word<(B+31)/32;word++){
            unsigned mask=prefixWord(int(bin)+1-32*word)^prefixWord(int(low)-32*word)^unsigned(-int(low>bin));
            if constexpr(span>=B-1)mask=~0u;
            if constexpr(B<32)mask&=(1u<<B)-1;
            words[off/32+word]|=mask<<(off&31);
        }
    }
    if constexpr(F<2)fillAxis<K,D,F+1,right>(x,selector,words);
}
template<int K,int D,bool right>
__device__ void strictWords(U x,U c,unsigned row,unsigned* dest){
    constexpr unsigned W=D/32,sz=1<<K,gwords=W/4;
    StrictAnchor<K> a(x,c);unsigned me=a.cross&1;
    #pragma unroll
    for(unsigned g=0;g<4;g++){
        unsigned words[gwords]{};
        if((right?(g&1):(g>>1))==me)fillAxis<K,D,0,right>(a,right?(g>>1):(g&1),words);
        #pragma unroll
        for(unsigned i=0;i<gwords;i++)dest[(g*gwords+i)*sz+row]=words[i];
    }
}
template<int K,int D,bool strict=false,bool stats=false>
__global__ __launch_bounds__(128) void binaryTile(const Tables* tab,Pair org,U tiles,Output* out){
    constexpr int size=1<<K,words=D/32;
    extern __shared__ unsigned area[];
    unsigned *L=area,*R=area+(strict?1:2)*words*size;U passes=0;
    unsigned tid=threadIdx.x,lane=tid&31,g=lane>>2,f=lane&3;
    // A second copy is selected by the low cross digit, constant in each physical panel.
    for(U begin=U(blockIdx.x)*32;begin<tiles;begin+=U(gridDim.x)*32){
        Pair batch=start(tab,begin,org);
        for(unsigned ix=0;ix<min(32ull,tiles-begin);ix++){
            Pair base=join(batch,localBase[ix]);
            for(unsigned i=tid;i<size;i+=blockDim.x){
                Pair p=tab->p[i],q=tab->q[i];
                if constexpr(strict){strictWords<K,D,false>(base.l^p.l,p.h,i,L);strictWords<K,D,true>(base.h^q.h,q.l,i,R);}
                else tensorWords<0,K,words>(secondCoord<K>(base.l^p.l,p.h),secondCoord<K>(base.h^q.h,q.l),i,L,R);
            }
            __syncthreads();
            for(unsigned panel=tid/32;panel<size*size/128;panel+=blockDim.x/32){
                unsigned pl=(panel/(size/8))*16,pr=(panel%(size/8))*8;
                unsigned pc=(tab->p[pl].h>>(64-K))&1,hc=(tab->q[pr].l>>(64-K))&1,d[4]{};
                unsigned *a=L+(strict?0:hc)*words*size+pl+g,*b=R+(strict?0:pc)*words*size+pr+g;
                #pragma unroll
                for(int j=0;j<words;j+=8){
                    unsigned off=(j+f)*size;
                    binaryMma(a[off],a[off+8],a[off+4*size],a[off+4*size+8],b[off],b[off+4*size],d);
                }
                #pragma unroll
                for(int z=0;z<4;z++)if(d[z]==(strict?3:4)){
                    if constexpr(stats)passes++;
                    Pair v=join(join(base,tab->p[pl+g+(z/2)*8]),tab->q[pr+2*f+(z&1)]);
                    verify(v.h,v.l,out);
                }
            }
            __syncthreads();
        }
    }
    if constexpr(stats){
        for(int i=16;i;i/=2)passes+=__shfl_down_sync(~0u,passes,i);
        if(!lane)atomicAdd(&out->leaves,passes);
    }
}

template<int F,int N,int stride,int declared>
__device__ void writeTwoMaps(Second l,unsigned *buf,unsigned pg){
    using P=CutPhase<7,F,N,true>;constexpr int bins=(declared==30&&F==2)?32:declared;
    constexpr unsigned span=(U(P::r)*2*bins+0xffffffffull)>>32;
    unsigned lane=threadIdx.x&31,tag=P::tag(l);
    unsigned p=prefix<5>((bins==30?__umulhi(tag,30u):(tag>>(32-__builtin_ctz(bins))))&31);
    unsigned m=p^__shfl_sync(~0u,p,bins==30?(lane<=span?lane+bins-1-span:lane-1-span):((lane-1-span)&31))^unsigned(-int(lane<=span));
    unsigned f=__ballot_sync(~0u,P::flip(l));
    auto store=[&](int c,unsigned bin,unsigned v){
        if constexpr(stride==2)buf[((F*2+c)*2+pg/2)*(declared==30?32:bins)*2+bin*2+(pg&1)]=v;
        else buf[((F*2+c)*(declared==30?32:bins)+bin)*stride+pg]=v;
    };
    if constexpr(bins<=32){
        unsigned anti=__shfl_sync(~0u,m,bins==30?(lane>=15?lane-15:lane+15):(lane^16));store(0,lane,m);store(1,lane,m^((m^anti)&f));
    }else{
        unsigned sign=__ballot_sync(~0u,tag>>31)^((lane<span)?~p:0);
        store(0,lane,m&~sign);store(0,lane+32,m&sign);
        store(1,lane,m&~(sign^f));store(1,lane+32,m&(sign^f));
    }
    if constexpr(F+1<N)writeTwoMaps<F+1,N,stride,declared>(l,buf,pg);
}
template<int F,int N,int stride,int declared>
__device__ void readTwoMaps(Second h,const unsigned* buf,unsigned pc,unsigned (&v)[4]){
    using P=CutPhase<7,F,N,true>;constexpr int bins=(declared==30&&F==2)?32:declared;
    unsigned t=P::tag(h)-P::off+P::r,b=bins==30?__umulhi(t,30u):t>>(32-__builtin_ctz(bins));
    unsigned alt=bins==30?((pc&P::flip(h))?(b>=15?b-15:b+15):b):b^(pc*P::flip(h)*(bins/2));uint2 a,c;
    if constexpr(stride==2){
        auto src=(const uint2*)(buf+(F*2+h.cross)*(declared==30?32:bins)*4);
        a=src[b];c=src[(declared==30?32:bins)+alt];
    }else{
        const unsigned *p=buf+(F*2+h.cross)*(declared==30?32:bins)*stride;
        a=*(const uint2*)(p+b*stride);c=*(const uint2*)(p+alt*stride+2);
    }
    if constexpr(!F){v[0]=a.x;v[1]=a.y;v[2]=c.x;v[3]=c.y;}
    else {v[0]&=a.x;v[1]&=a.y;v[2]&=c.x;v[3]&=c.y;}
    if constexpr(F+1<N)readTwoMaps<F+1,N,stride,declared>(h,buf,pc,v);
}
template<int N,int stride,bool ring,int groups,int bins=32,int carry=0,int checkMode=0>
__global__ __launch_bounds__(128*groups,2) void sharedTile7(
    const Tables* __restrict__ tab,const Pair* __restrict__ delta,Pair org,U tiles,Output* out){
    constexpr unsigned B=32;
    __shared__ __align__(16) unsigned bm[2][groups][N*2*(bins==30?32:bins)*(stride==2?4:stride)];
    __shared__ __align__(16) unsigned carryMasks[2][groups][carry?8:1][4];
    __shared__ unsigned queues[groups*4][64];
    unsigned row=threadIdx.x%128,g=threadIdx.x/128,lane=row&31;
    Pair p=tab->p[row],q=tab->q[row];
    unsigned pc=(tab->p[64].h>>57)&1;
    auto queue=queues[threadIdx.x/32];
    for(U begin=U(blockIdx.x)*B*groups;begin<tiles;begin+=U(gridDim.x)*B*groups){
        Pair batch=start(tab,begin,org);
        unsigned filled=0,head=0;
        auto check=[&](unsigned id){
            Pair base=join(batch,localBase[id>>14]);
            Pair v;
            if constexpr(checkMode==1)v=join(join(base,tab->p[id&127]),tab->q[(id>>7)&127]);
            else v=join(base,delta[id&16383]);
            if constexpr(checkMode==2)confirm(v,out);else verify(v.h,v.l,out);
        };
        unsigned n=min(U(B*groups),tiles-begin);
        for(unsigned ix=0;ix<n;ix+=groups){
            unsigned local=ix+g;Pair base=join(batch,localBase[local]);auto buf=bm[(ix/groups)&1][g];
            writeTwoMaps<0,N,stride,bins>(secondCoord<7>(base.l^p.l,p.h),buf,row/32);
            if constexpr(carry){
                unsigned ly=unsigned(mid(base.l^p.l)),aa=__ballot_sync(~0u,ly&1),bb=__ballot_sync(~0u,ly&2),v;
                if constexpr(carry==2){
                    unsigned wanted=(2-lane)&3;v=(aa^unsigned(-int(wanted&1)))|(bb^unsigned(-int(wanted>>1)));
                }else{
                    unsigned cc=__ballot_sync(~0u,ly&4)^unsigned(-int(bool(lane&4)));
                    switch(lane&3){
                        case 0:v=(aa&bb)|(~cc&~bb);break;
                        case 1:v=bb|(~aa&~cc);break;
                        case 2:v=(~bb&aa)|(bb&(~aa|cc));break;
                        default:v=~bb|(cc&~aa);
                    }
                }
                if(lane<(1u<<carry))carryMasks[(ix/groups)&1][g][lane][row/32]=v;
            }
            auto h=secondCoord<7>(base.h^q.h,q.l);
            __syncthreads();
            if(local>=n)continue;
            unsigned v[4];readTwoMaps<0,N,stride,bins>(h,buf,pc,v);
            if constexpr(carry){
                unsigned raw=unsigned(mid(base.h^q.h))&((1u<<carry)-1);
                uint4 masks=*(const uint4*)carryMasks[(ix/groups)&1][g][raw];
                v[0]&=masks.x;v[1]&=masks.y;v[2]&=masks.z;v[3]&=masks.w;
            }
            unsigned a=v[0]|v[1],b=v[2]|v[3],low=v[1]|v[3];
            unsigned dup=(a&b)|(v[0]&v[1])|(v[2]&v[3]),bits=(a|b)^dup;
            unsigned origin=(local<<14)|(row<<7);
            if(__any_sync(~0u,dup)){
                #pragma unroll
                for(int j=0;j<4;j++)for(unsigned z=v[j]&dup;z;z&=z-1)check(origin|(j<<5)|(__ffs(z)-1));
            }
            if constexpr(ring){
                for(unsigned live;(live=__ballot_sync(~0u,bits));){
                    if(bits){unsigned bit=bits&-bits;queue[(head+filled+__popc(live&((1u<<lane)-1)))&63]=
                        origin|(__ffs(bits)-1)|(unsigned(bool(bit&low))<<5)|(unsigned(bool(bit&b))<<6);bits^=bit;}
                    filled+=__popc(live);__syncwarp();
                    if(filled>=32){check(queue[(head+lane)&63]);filled-=32;head^=32;__syncwarp();}
                }
            }else while(bits){unsigned bit=bits&-bits;check(origin|(__ffs(bits)-1)|(unsigned(bool(bit&low))<<5)|(unsigned(bool(bit&b))<<6));bits^=bit;}
        }
        if constexpr(ring){if(lane<filled)check(queue[(head+lane)&63]);__syncwarp();}
        // All teams finish reading the previous batch before its buffers are reused.
        __syncthreads();
    }
}

// The macro-tile computes each 64-bit multiply once. Restore the low bits of all
// three erased digits jointly for each known opposite 64-row group.
template<int K> struct MacroWord {
    U raw;
    unsigned z,x,middle,bottom,own;
    __device__ MacroWord(U word,U cross){
        constexpr int p=64-K;
        constexpr U top=~0ull<<p;
        U w=word*I2,y=w^(w>>27)^(w>>54);
        raw=(y&~(top|(top>>27)|(top>>54)))*I1;
        z=unsigned(w>>p);x=unsigned(word>>p);
        middle=unsigned(w>>(p-27));bottom=middle^unsigned(w>>(p-54));
        own=unsigned(cross>>58);
    }
    __device__ Lifted restore(unsigned other,const U* lut)const{
        constexpr int r=K-6;constexpr unsigned M=(1u<<r)-1;
        unsigned a=z+unsigned(I2)*(other-2*(other&x)),b=a^middle,c=a^bottom;
        unsigned key=((a&M)<<(2*r))|((b&M)<<r)|(c&M);
        unsigned phase=unsigned((raw+lut[key])>>27);
        // FastLiftPhase expresses the three-digit parities in terms of z, z>>27, z>>54.
        return {phase,a<<(31-r),middle<<(31-r),(bottom^middle)<<(31-r),own<<31};
    }
};
template<int K,int F=0>
__device__ void macroWrite(Lifted x,unsigned *p,unsigned page){
    constexpr unsigned pairs=1<<(K-6);
    using P=FastLiftPhase<6,F,3>;constexpr unsigned span=(2ull*P::r*32+0xffffffffull)>>32;
    unsigned lane=threadIdx.x&31,idx=(P::tag(x)-P::r)>>27,pr=prefix<5>(idx);
    unsigned v=pr^__shfl_sync(~0u,pr,(lane-1-span)&31)^unsigned(-int(lane<=span));
    p[((F*pairs+page/2)*32+lane)*2+(page&1)]=v;
    if constexpr(F<2)macroWrite<K,F+1>(x,p,page);
}
template<int K,int F=0>
__device__ void macroRead(Lifted x,const unsigned *p,unsigned pair,unsigned (&v)[2]){
    constexpr unsigned pairs=1<<(K-6);
    using P=FastLiftPhase<6,F,3>;
    unsigned id=(P::tag(x)-P::off)>>27;
    uint2 m=*(const uint2*)(p+((F*pairs+pair)*32+id)*2);
    if constexpr(F==0){v[0]=m.x;v[1]=m.y;}else{v[0]&=m.x;v[1]&=m.y;}
    if constexpr(F<2)macroRead<K,F+1>(x,p,pair,v);
}
template<int K,bool separate,bool ring> __global__ __launch_bounds__(1<<K,2) void macroTile(
    const Tables* __restrict__ tab,const Pair* __restrict__ delta,Pair org,U tiles,Output* out){
    constexpr unsigned size=1<<K,groups=size/64,area=size*size,r=K-6;
    __shared__ __align__(16) unsigned maps[2][groups][3*size];
    __shared__ unsigned queues[size/32][64],selectors[groups];
    __shared__ U lut[1<<(3*r)];
    unsigned row=threadIdx.x,lane=row&31;
    if(row<(1u<<(3*r))){
        U a=row>>(2*r),b=(row>>r)&(groups-1),c=row&(groups-1);
        lut[row]=I1*((a<<(64-K))+(b<<(64-K-27))+(c<<(64-K-54)));
    }
    Pair p=tab->p[row],q=tab->q[row];
    if(!(row&63))selectors[row>>6]=unsigned(p.h>>(64-K))&(groups-1);
    unsigned s=unsigned(q.l>>(64-K))&(groups-1);auto queue=queues[row/32];
    __syncthreads();
    for(U begin=U(blockIdx.x)*32;begin<tiles;begin+=U(gridDim.x)*32){
        Pair batch=start(tab,begin,org);unsigned head=0,fill=0,nt=min(32ull,tiles-begin);
        auto check=[&](unsigned id){
            Pair base=join(batch,localBase[id>>(2*K)]);
            Pair v;
            if constexpr(separate)v=join(join(base,tab->p[id&(size-1)]),tab->q[(id>>K)&(size-1)]);
            else v=join(base,delta[id&(area-1)]);
            verify(v.h,v.l,out);
        };
        for(unsigned ix=0;ix<nt;ix++){
            Pair base=join(batch,localBase[ix]);MacroWord<K> left(base.l^p.l,p.h),right(base.h^q.h,q.l);
            #pragma unroll
            for(unsigned group=0;group<groups;group++)macroWrite<K>(left.restore(group,lut),maps[ix&1][group],row/32);
            __syncthreads();
            unsigned bits[groups][2],active=0,dup=0,label[K-5]{};
            #pragma unroll
            for(unsigned group=0;group<groups;group++){
                macroRead<K>(right.restore(selectors[group],lut),maps[ix&1][s],group,bits[group]);
                #pragma unroll
                for(int j=0;j<2;j++){unsigned v=bits[group][j];dup|=active&v;active|=v;
                    #pragma unroll
                    for(int b=0;b<K-5;b++)if((2*group+j)&(1<<b))label[b]|=v;
                }
            }
            unsigned origin=(ix<<(2*K))|(row<<K);
            if(__any_sync(~0u,dup)){
                #pragma unroll
                for(unsigned group=0;group<groups;group++){
                    #pragma unroll
                    for(int j=0;j<2;j++)for(unsigned z=bits[group][j]&dup;z;z&=z-1)
                        check(origin|((2*group+j)*32)|(__ffs(z)-1));
                }
            }
            active^=dup;
            auto idFor=[&](unsigned z){
                unsigned bit=z&-z,id=origin|(__ffs(z)-1);
                #pragma unroll
                for(int b=0;b<K-5;b++)id|=unsigned(bool(label[b]&bit))<<(5+b);
                return id;
            };
            if constexpr(ring){
                for(unsigned live;(live=__ballot_sync(~0u,active));){
                    if(active){queue[(head+fill+__popc(live&((1u<<lane)-1)))&63]=idFor(active);active&=active-1;}
                    fill+=__popc(live);__syncwarp();
                    if(fill>=32){check(queue[(head+lane)&63]);head^=32;fill-=32;__syncwarp();}
                }
            }else while(active){check(idFor(active));active&=active-1;}
        }
        if constexpr(ring){if(lane<fill)check(queue[(head+lane)&63]);__syncwarp();}
        __syncthreads();
    }
}
