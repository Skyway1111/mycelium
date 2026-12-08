#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif
using U=uint64_t;
struct Pos {int x,y,z; bool operator==(const Pos&)const=default;};
struct Raw {
    U a,b;
    HD static U mix(U x){x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
    HD static U rot(U x,int b){return (x<<b)|(x>>(64-b));}
    HD explicit Raw(U seed){U s=seed^0x6a09e667f3bcc909ULL;a=mix(s);b=mix(s+0x9e3779b97f4a7c15ULL);}
    HD U next(){U l=a,h=b,out=rot(l+h,17)+l;h^=l;a=rot(l,49)^h^(h<<21);b=rot(h,28);return out;}
    HD unsigned bits(int n){return next()>>(64-n);}
    HD U odd(){U hi=bits(32);int32_t lo=bits(32);return ((hi<<32)+U(lo))|1;}
};
template<class R> HD int bounded(R&r,unsigned n){
    unsigned v=r.bits(31);
    if((n&(n-1))==0)return (U(v)*n)>>31;
    for(;;){unsigned rem=v%n;if(v-rem+n-1<=0x7fffffff)return rem;v=r.bits(31);}
}
template<class R> HD float fraction(R&r){return r.bits(24)*0x1p-24f;}
template<class R> HD bool gate(R&r,int id){
    if(id==1 || id==20)return fraction(r)<(id==1?1.f/64:1.f/9);
    return true;
}
template<class R> HD Pos position(R&r,int id){
    int x=bounded(r,16),z=bounded(r,16),y;
    if(id==1)y=-64+bounded(r,57);
    else if(id==19)y=-64+bounded(r,61);
    else {y=-144+bounded(r,81);y+=bounded(r,81);}
    return {x,y,z};
}
HD int salt(int id){return (id==1?30000:60000)+id;}
