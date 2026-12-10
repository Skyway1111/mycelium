#include "observation.hpp"
#include <iostream>
// Enumerate difference prefixes compatible with the affine chart and the run bound.
int main(int argc,char**argv){
    if(argc<6||argc>8){std::cerr<<"runs N ROWS BITS AUDIT [PLANT_HEX|-] [small]\n";return 2;}
    int n=atoi(argv[1]),bits=atoi(argv[3]);bool audit=atoi(argv[4]);Model f(n);
    auto af=read(n,argv[2]);bool small=argc>=7&&std::string(argv[6])=="small";
    U g=small?1:G,k1=small?1:K1,k2=small?1:K2;
    auto forward=[&](U u){u&=f.m;U v=(u^(u>>f.a))*k1&f.m;return (v^(v>>f.b))*k2&f.m;};
    auto inverse=[&](U x){return f.unshift(f.unshift(x*inv(k2)&f.m,f.b)*inv(k1)&f.m,f.a);};
    if(bits<0||bits>n||(audit&&bits>28))return 2;
    Pair base=af.origin;
    if(std::string(argv[5])!="-"){
        U u=std::stoull(argv[5],nullptr,16);base={forward(u+g),forward(u)};
        for(auto r:af.rows)if((std::popcount((r.l&base.l)^(r.h&base.h))&1)!=r.rhs)throw std::runtime_error("invalid origin");
    }
    auto mult=[](U z){return z==1?1:int(std::bit_width(z-1))+2;};
    int cap=std::min(n,4*(int(std::bit_width(g))+2)*mult(k1)*mult(k2));
    Basis pivot{},kernel{};int nullity=0;
    for(int i=0;i<bits;i++){
        Pair v=af.axes[i];
        while(U d=v.h^v.l){int j=std::bit_width(d)-1;
            if(!(pivot[j].h^pivot[j].l)){pivot[j]=v;break;}v=v^pivot[j];}
        if(v.h==v.l)kernel[nullity++]=v;
    }
    std::vector<U> hits,ref;unsigned __int128 words=0,checks=0;
    auto expand=[&](auto&& self,int i,Pair v)->void{
        if(i){self(self,i-1,v);self(self,i-1,v^kernel[i-1]);return;}
        checks++;U u=inverse(v.l);if(forward(u+g)==v.h)hits.push_back(u);
    };
    auto walk=[&](auto&& self,int bit,Pair v,int last,int count)->void{
        if(bit<0){words++;expand(expand,nullity,v);return;}
        auto follow=[&](Pair w){int value=(w.h^w.l)>>bit&1,nr=count+(value!=last);if(nr<=cap)self(self,bit-1,w,value,nr);};
        follow(v);if(pivot[bit].h^pivot[bit].l)follow(v^pivot[bit]);
    };
    walk(walk,n-1,base,-1,0);
    if(audit){
        Pair q=base;for(U i=0;i<(1ull<<bits);i++){
            U u=(inverse(q.h)-g)&f.m;if(forward(u)==q.l)ref.push_back(u);
            if(i+1<(1ull<<bits))q=q^af.axes[std::countr_zero(i+1)];
        }
        std::sort(ref.begin(),ref.end());std::sort(hits.begin(),hits.end());
        if(ref!=hits)throw std::runtime_error("difference solver differs from graph oracle");
    }
    auto dec=[](unsigned __int128 v){std::string s;do{s+=char('0'+v%10);v/=10;}while(v);std::reverse(s.begin(),s.end());return s;};
    std::cout<<"{\"n\":"<<n<<",\"bits\":"<<bits<<",\"runs\":"<<cap<<",\"nullity\":"<<nullity<<",\"words\":"<<dec(words)
        <<",\"checks\":"<<dec(checks)<<",\"hits\":[";
    for(size_t i=0;i<hits.size();i++)std::cout<<(i?",\"":"\"")<<std::hex<<hits[i]<<std::dec<<"\"";
    std::cout<<"]}\n";
}
