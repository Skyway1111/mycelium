#include <chrono>
#include <cstring>
#include <inttypes.h>
#include <iostream>
#include <vector>
namespace original {
#define main upstream_unused_main
#include "../../ref/decorationreverse.cu"
#undef main
}
template<int B> struct Geometry;
template<int Mode> D bool test(U,U,W,W,Params);
template<int Mode> D void auditProducts(U w,U za,U zb,Params p,Output* out) {
    int64_t a,b;
    U u=w^X;
    original::compute_ab(u,a,b);
    U target=(U(a)*U(int64_t(int32_t(p.x)))*16+U(b)*U(int64_t(int32_t(p.z)))*16)^w;
    constexpr int shift=targetShift<Mode>();
    W rhs=(w^target)>>(p.f-1+shift);
    bool pass;
    if constexpr(Mode>=29) pass=screen<Mode>(za,zb,rhs,p);
    else pass=test<Mode>(first(u),first(u+G),rhs,131071,p);
    U s=(target^(U(p.x)+p.z)*16)&mask(p.f);
    if((za^(za>>31))!=original::mix64(u) || (zb^(zb>>31))!=original::mix64(u+G)
       || !pass || forward(w,p)!=target || s!=(w&mask(p.f))) atomicAdd(&out->count,1ull);
}
template<int B,int Mode> D void auditSquare(U w,U tile,U za,U zb,Params p,Output* out) {
    U rank=Geometry<B>::rank(w,p);
    if(rank>>(2*B)!=tile || Geometry<B>::seed(rank,p)!=w) atomicAdd(&out->count,1ull);
    auditProducts<Mode>(w,za,zb,p,out);
}
template<int Mode> D void auditFirst(U w,U pa,U pb,Params p,Output* out) {
    auditProducts<Mode>(w,(pa^(pa>>27))*M2,(pb^(pb>>27))*M2,p,out);
}
