#pragma once
#include <algorithm>
#include <array>
#include <cstdint>

using W=std::uint64_t;
W low(int bits) {return bits==64?~W(0):(W(1)<<bits)-1;}
W invshift(W x,int b) {for(int j=b;j<64;j*=2)x^=x>>j;return x;}
template<class Fn> void subwords(W mask,Fn f) {
    W v=0;
    do {f(v);v=(v-mask)&mask;} while(v);
}

template<class Emit>
void generate_prefixes(int n,int b,int r,W delta,W fixedL,W tagL,W fixedH,W tagH,Emit lift) {
    int q=(n-b)/2,p=n-q,s=n-2*b,e=std::clamp(r-b,0,q),ell=std::min(s,e);
    auto finish=[&](W l0,W h0) {
        W varied=low(p)&~low(ell)&~fixedL;
        subwords(varied,[&](W lv){
            W l=l0|(tagL&~low(ell))|lv;
            int m=std::max(0,e-s);
            W mm=low(m);
            W upper=(l>>(b+s))&mm, lower=(l>>s)^upper;
            std::array<W,4> seen{};
            int used=0;
            for(unsigned c=0;c<(m?4u:1u);++c) {
                W tag=((lower+(delta>>s)+(c&1)) ^ (upper+(delta>>(b+s))+(c>>1)))&mm;
                if(std::find(seen.begin(),seen.begin()+used,tag)!=seen.begin()+used) continue;
                seen[used++]=tag;
                W h=h0|(tag<<s);
                if((h^tagH)&fixedH&low(e)) continue;
                h|=tagH&~low(e);
                subwords(low(q)&~low(e)&~fixedH,[&](W v){lift(l,h|v);});
            }
        });
    };
    auto prefix=[&](auto&& visit,int i,unsigned states,W l,W h)->void {
        if(i==ell) {finish(l,h);return;}
        std::array<unsigned,4> next{};
        unsigned g=(delta>>i)&1,j=(delta>>(i+b))&1;
        for(unsigned c=0;c<4;++c) if(states>>c&1) for(unsigned x=0;x<2;++x) for(unsigned y=0;y<2;++y) {
            unsigned xx=x+g+(c&1),yy=y+j+(c>>1);
            next[(x^y)+2*((xx^yy)&1)]|=1u<<((xx>>1)+2*(yy>>1));
        }
        for(unsigned lab=0;lab<4;++lab) if(next[lab]){
            W ll=l|(W(lab&1)<<i),hh=h|(W(lab>>1)<<i);
            if(((ll^tagL)&fixedL&(W(1)<<i)) || ((hh^tagH)&fixedH&(W(1)<<i)))continue;
            visit(visit,i+1,next[lab],ll,hh);
        }
    };
    prefix(prefix,0,5,0,0);
}
