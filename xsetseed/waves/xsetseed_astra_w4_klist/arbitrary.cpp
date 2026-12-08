#include "coarse_prefix.hpp"
#include <bit>
#include <iostream>
#include <string>
#include <vector>

W inverse_odd(W x) {
    W v=1;
    for(int i=0;i<6;++i)v*=2-x*v;
    return v;
}
W linear_image(W v,const std::vector<W>& columns) {
    W result=0;
    while(v) {result^=columns[std::countr_zero(v)];v&=v-1;}
    return result;
}

struct HighSystem {
    std::array<W,64> pivot{}, witness{};
    std::vector<W> kernel;
    void add(W syndrome,W coordinates) {
        while(syndrome) {
            int i=std::bit_width(syndrome)-1;
            if(!pivot[i]) {pivot[i]=syndrome;witness[i]=coordinates;return;}
            syndrome^=pivot[i];coordinates^=witness[i];
        }
        kernel.push_back(coordinates);
    }
    bool solve(W syndrome,W& coordinates) const {
        coordinates=0;
        while(syndrome) {
            int i=std::bit_width(syndrome)-1;
            if(!pivot[i])return false;
            syndrome^=pivot[i];coordinates^=witness[i];
        }
        return true;
    }
};

int main(int argc,char** argv) {
    if(argc!=1 && argc!=5) {
        std::cerr<<"optional arguments: fixed_left_mask left_value fixed_right_mask right_value (hex)\n";
        return 2;
    }
    int n,r;
    W delta,k1,k2,g,target;
    if(!(std::cin>>std::dec>>n>>r>>std::hex>>delta>>k1>>k2>>g>>target)
        || n<12 || n>64 || r<0 || r>n || !(k1&1) || !(k2&1)) return 2;
    W mask=low(n);
    int a=(30*n+32)/64,b=(27*n+32)/64,q=(n-b)/2,p=n-q;
    std::vector<W> left(n),right(n);
    for(int i=0;i<n;++i){
        W l,h;
        if(!(std::cin>>l>>h) || ((l|h)&~mask))return 2;
        for(int j=0;j<n;++j) {
            left[j]|=((l>>j)&1)<<i;
            right[j]|=((h>>j)&1)<<i;
        }
    }
    W fl=0,tl=0,fh=0,th=0;
    if(argc==5) {
        fl=std::stoull(argv[1],nullptr,16);tl=std::stoull(argv[2],nullptr,16);
        fh=std::stoull(argv[3],nullptr,16);th=std::stoull(argv[4],nullptr,16);
        if((fl&~low(p)) || (fh&~low(q)) || (tl&~fl) || (th&~fh)) return 2;
    }
    HighSystem high;
    for(int i=p;i<n;++i)high.add(left[i],W(1)<<(i-p));
    for(int i=q;i<n;++i)high.add(right[i],W(1)<<i);
    W ik1=inverse_odd(k1),ik2=inverse_odd(k2);
    delta&=low(r);
    generate_prefixes(n,b,r,delta,fl,tl,fh,th,[&](W l,W h){
        W xl=k2*l&low(p),xh=k2*h&low(q),hi;
        if(!high.solve(target^linear_image(xl,left)^linear_image(xh,right),hi))return;
        auto visit=[&](auto&& self,size_t i,W v)->void{
            if(i<high.kernel.size()) {
                self(self,i+1,v);self(self,i+1,v^high.kernel[i]);return;
            }
            W x=xl|((v&low(q))<<p),y=xh|(v&~low(q));
            W yl=invshift(ik2*x&mask,b),yh=invshift(ik2*y&mask,b);
            if(((yh-yl)&low(r))!=delta)return;
            W raw=invshift(ik1*yl&mask,a),other=(raw+g)&mask;
            if((k1*(other^(other>>a))&mask)==yh)std::cout<<std::hex<<raw<<"\n";
        };
        visit(visit,0,hi);
    });
}
