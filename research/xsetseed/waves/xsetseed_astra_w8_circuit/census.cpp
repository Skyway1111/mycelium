#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>
using U=uint64_t;
using W=__uint128_t;
constexpr U seed=0x61b984c9b31eec45ULL, stride=0x9e3779b97f4a7c15ULL;
constexpr U k1=0xbf58476d1ce4e5b9ULL, native=0x94d049bb133111ebULL, taps=0xd1b54a32d192ed03ULL;
U mask(int n){return n==64?~U(0):(U(1)<<n)-1;}
int top(W x){return (x>>64)?127-std::countl_zero(U(x>>64)):63-std::countl_zero(U(x));}

int dimension(const std::vector<W>& points){
    std::array<W,128> base{};
    int rank=0;
    for(W x:points){
        x^=points.front();
        while(x){
            int i=top(x);
            if(!base[i]){base[i]=x; ++rank; break;}
            x^=base[i];
        }
    }
    return rank;
}

// Evaluate all multilinear monomials until the binary evaluation space saturates.
std::array<int,2> hilbert(const std::vector<W>& points,int n,int d){
    int h=points.size();
    if(d+1==h)return {h,h==1?0:1};
    std::array<U,64> base{};
    int rank=0;
    auto add=[&](U v){
        while(v){
            int i=63-std::countl_zero(v);
            if(!base[i]){base[i]=v;++rank;return true;}
            v^=base[i];
        }
        return false;
    };
    add(mask(h));
    std::vector<U> coords;
    for(int i=0;i<2*n;i++){
        U word=0;
        for(int j=0;j<h;j++)word|=U(((points[j]^points[0])>>i)&1)<<j;
        if(add(word))coords.push_back(word);
    }
    if(rank!=d+1)std::abort();
    int quad=0,degree=1;
    while(rank<h){
        ++degree;
        auto prev=base;
        for(U x:coords){
            for(U y:prev)if(y)add(x&y);
            if(rank==h)break;
        }
        if(degree==2)quad=rank;
    }
    return {quad,degree};
}

template<class T> U excess(std::vector<T>& pairs){
    std::sort(pairs.begin(),pairs.end());
    U e=0;
    for(size_t i=0;i<pairs.size();){
        size_t j=i+1;
        while(j<pairs.size() && pairs[i]==pairs[j])++j;
        U k=j-i;
        e+=4*k*(k-1);
        i=j;
    }
    return e;
}

U energy(const std::vector<W>& points,int n,int low){
    U h=points.size(),e=3*h*h-2*h;
    if(n<=24){
        std::vector<U> pairs;
        pairs.reserve(h*(h-1)/2);
        for(size_t i=0;i<h;i++)
            for(size_t j=0;j<i;j++)pairs.push_back(U(points[i]^points[j]));
        return e+excess(pairs);
    }
    std::array<std::vector<W>,32> buckets;
    for(W x:points)buckets[(x>>low)&31].push_back(x);
    std::vector<W> pairs;
    for(int t=0;t<32;t++){
        pairs.clear();
        for(int i=0;i<32;i++){
            int j=i^t;
            if(j<i)continue;
            auto& a=buckets[i];
            auto& b=buckets[j];
            for(size_t u=0;u<a.size();u++)
                for(size_t v=0;v<(i==j?u:b.size());v++)pairs.push_back(a[u]^b[v]);
        }
        e+=excess(pairs);
    }
    return e;
}

#include "intersection.hpp"

int main(int argc,char**argv){
    if(argc!=2 && argc!=3)return 2;
    int n=std::stoi(argv[1]);
    if((n<12||n>24)&&n!=64)return 2;
    if(argc==3){
        if(n>24 || std::string(argv[2])!="join")return 2;
        intersections(n,false);
        return intersections(n,true);
    }
    int a=(30*n+32)/64,b=(27*n+32)/64,q=(n-a)/2,p=n-q;
    U Nmask=mask(n),kseed=seed&Nmask;
    auto raw=[&](U u){return u^(u>>a);};
    auto fout=[&](U v,U mult){U y=(v*k1)&Nmask;return ((y^(y>>b))*mult)&Nmask;};
    U planted=raw(kseed)&mask(p), shortkey=raw((kseed+stride)&Nmask)&mask(q);
    for(U mult:{native,taps}){
        std::map<std::array<U,5>,U> hist;
        std::vector<std::vector<W>> bins(1<<q);
        std::vector<U> keys;
        for(U lo=(n==64?planted:0);lo<=(n==64?planted:mask(p));lo++){
            for(U z=0;z<=mask(q);z++){
                U v=lo|(z<<p),u=v^(v>>a)^(v>>(2*a)),w=raw((u+stride)&Nmask),c=w&mask(q);
                if(n==64 && c!=shortkey)continue;
                if(bins[c].empty())keys.push_back(c);
                bins[c].push_back(W(fout(v,mult))|(W(fout(w,mult))<<n));
            }
            for(U key:keys){
                auto& xs=bins[key];
                int d=dimension(xs);
                auto hd=n<=24?hilbert(xs,n,d):std::array<int,2>{0,0};
                hist[{xs.size(),U(d),energy(xs,n,p-b),U(hd[0]),U(hd[1])}]++;
                xs.clear();
            }
            keys.clear();
        }
        for(auto& [stat,count]:hist)
            std::cout<<n<<','<<(mult==native?"native":"tap")<<','<<stat[0]<<','<<stat[1]<<','<<stat[2]<<','<<stat[3]<<','<<stat[4]<<','<<count<<'\n';
    }
}
