#pragma once
#include <array>
#include <algorithm>
#include <string>
#include <type_traits>
#include <bit>
#include <cstdint>
using U=uint64_t;
using Wide=__uint128_t;
using State=std::array<U,2>;
#ifdef PACKED
constexpr bool packed=true;
#else
constexpr bool packed=false;
#endif
using Count=std::conditional_t<packed,Wide,U>;
inline std::string decimal(Count n){
    std::string s;
    do{s.push_back(char('0'+n%10));n/=10;}while(n);
    std::reverse(s.begin(),s.end());return s;
}
struct Record {
    State state;
    U ca,cb,out;
};
Record step(State& s) {
    auto [l,h]=s;
    U sum=l+h, rot=std::rotl(sum,17), out=rot+l, t=l^h;
    s={std::rotl(l,49)^t^(t<<21),std::rotl(t,28)};
    return {{l,h},(l&h)|((l|h)&~sum),(rot&l)|((rot|l)&~out),out};
}
State pack(const std::array<U,4>& r){
    State label{};
    for(int k:{0,2}){
        U low=r[k+1]>>32;
        label[k/2]=((r[k]>>32)-(low>>31))<<32 | low | 1;
    }
    return label;
}
