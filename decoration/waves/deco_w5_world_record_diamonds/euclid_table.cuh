#pragma once
// Each entry contains the common Euclidean quotient prefix of one interval.
// Products are unsigned modulo 2^64. The reduced x coordinates themselves fit in 60 bits.
struct Jump {short a,b,c,d;};
inline std::vector<Jump> euclidTable(){
    std::vector<Jump> table(1<<15);
    for(unsigned i=0;i<table.size();i++){
        i64 wl=i64{1}<<35,wh=wl,vl=i64(i)<<20,vh=((i64(i)+1)<<20)-1;
        int a=1,b=0,c=0,d=1;
        while(vl>0 && vh>0 && wl/vl==wh/vh){
            int q=int(wl/vl),na=c,nb=d,nc=a-q*c,nd=b-q*d;
            if(std::max(std::abs(nc),std::abs(nd))>512)break;
            i64 rl=wl-q*vl,rh=wh-q*vh;wl=vl;vl=rl;wh=vh;vh=rh;
            a=na;b=nb;c=nc;d=nd;
        }
        table[i]={short(a),short(b),short(c),short(d)};
    }
    return table;
}
__device__ __forceinline__ i64 linear(short a,i64 x,short b,i64 y){return i64(u64(i64(a))*u64(x)+u64(i64(b))*u64(y));}
__global__ void prepareJump(const Fragments*tables,Keys*keys,const Jump*jump,u64 start,unsigned count,i64 radius,u64 columnLimit){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    u64 seed=((start+i)<<4)|10,u=seed^silver;
    auto& f=tables[(unsigned(start%matrix)+i)/matrix];
    unsigned j=unsigned(u>>cut)&(rows-1),k=unsigned(u>>4)&(columns-1);
    unsigned b=j+(((u&lowmask)+(golden&lowmask))>>cut);
    Rng r{finish(f.a_high[j]+f.a_low[k]),finish(f.b_high[b]+f.b_low[b>f.last][k])};
    u64 inv=inverse(r.odd_long());
    Vec w{i64(modulus),0},v{i64(r.odd_long()*inv&mask),-1};
    #pragma unroll
    for(int round=0;round<3;round++){
        if(v.x<=(i64{1}<<35))break;
        unsigned bin=round==0?unsigned(u64(v.x)>>45):min(32767u,__float2uint_rz(__fdividef(float(v.x)*32768.f,float(w.x))));
        Jump m=jump[bin];
        i64 wx=linear(m.a,w.x,m.b,v.x),vx=linear(m.c,w.x,m.d,v.x);
        if(vx<0 || wx<vx || vx>=v.x)break;
        i64 wz=linear(m.a,w.z,m.b,v.z),vz=linear(m.c,w.z,m.d,v.z);
        w={wx,wz};v={vx,vz};
    }
    while(v.x>(i64{1}<<30)){
        i64 q=__float2uint_rz(__fdividef(float(w.x),float(v.x))),res=w.x-q*v.x;
        if(res<0 || res>=v.x){q=u64(w.x)/u64(v.x);res=w.x-q*v.x;}
        Vec next{res,w.z-q*v.z};w=v;v=next;
    }
    float dot=float(w.x)*float(v.x)+float(w.z)*float(v.z),norm=float(v.x)*float(v.x)+float(v.z)*float(v.z);
    i64 projection=__float2ll_rn(__fdividef(dot,norm));w.x-=projection*v.x;w.z-=projection*v.z;
    u64 vl=abs64(v.x)+abs64(v.z),wl=abs64(w.x)+abs64(w.z);
    if(wl<vl){Vec tmp=w;w=v;v=tmp;u64 l=wl;wl=vl;vl=l;}
    keys[i]={-u64(v.z)*inv,vl*radius,u64(w.z)*inv,wl>columnLimit?modulus/2:wl*radius};
}
