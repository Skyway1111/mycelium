#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include <algorithm>
using U=unsigned long long;
constexpr U G=0x9e3779b97f4a7c15ull,K1=0xbf58476d1ce4e5b9ull,K2=0x94d049bb133111ebull;
constexpr U inv(U k){U v=1;for(int i=0;i<6;i++)v*=2-k*v;return v;}
constexpr U I1=inv(K1),I2=inv(K2);
constexpr U mask(int n){return n==64?~0ull:(1ull<<n)-1;}
U randword(U& s){s+=G; U v=s;v=(v^(v>>30))*K1;v=(v^(v>>27))*K2;return v^(v>>31);}
struct alignas(16) Pair {U h=0,l=0; Pair operator^(Pair b)const{return {h^b.h,l^b.l};}};
using Basis=std::array<Pair,64>;
U lin(const std::array<U,64>& c,U x){U v=0;while(x){v^=c[std::countr_zero(x)];x&=x-1;}return v;}
struct Matrix {std::array<U,64> col{},inverse{};};
Matrix random_matrix(int n,U& s){
    Matrix b;std::array<U,64> piv{},rep{};
    for(int i=0;i<n;i++){
        U v,r;
        do{v=randword(s)&mask(n);b.col[i]=v;r=1ull<<i;
           for(int j=n-1;j>=0;j--)if((v>>j&1)&&piv[j]){v^=piv[j];r^=rep[j];}
        }while(!v);
        int j=63-std::countl_zero(v);piv[j]=v;rep[j]=r;
    }
    for(int i=0;i<n;i++){U v=1ull<<i,r=0;while(v){int j=63-std::countl_zero(v);v^=piv[j];r^=rep[j];}b.inverse[i]=r;}
    return b;
}
struct Model{
    int n,a,b;U m;
    Model(int width):n(width),a((30*n+32)/64),b((27*n+32)/64),m(mask(n)){}
    U unshift(U x,int s)const{for(int i=s;i<n;i*=2)x^=x>>i;return x;}
    U f(U u)const{u&=m;U y=(u^(u>>a))*K1&m;return (y^(y>>b))*K2&m;}
    U y(U x)const{return unshift(x*I2&m,b);}
    U u(U x)const{return unshift(y(x)*I1&m,a);}
};
struct Geometry {
    Basis v{};std::array<U,64> echelon{};int size=0,k=0,rectangle_bits=0;
    bool add(Pair p){U x=p.h;while(x){int j=63-std::countl_zero(x);if(!echelon[j]){echelon[j]=x;v[size++]=p;return true;}x^=echelon[j];}return false;}
    Geometry(int n,int requested,const Matrix& b){
        for(int i=0;i<requested;i++)add({1ull<<(n-1-i),b.col[n-1-i]});
        for(int i=0;i<requested;i++)add({b.inverse[n-1-i],1ull<<(n-1-i)});
        // Use the exact sum dimension. Intersection is spanned by the first group.
        k=requested;rectangle_bits=size;
        for(int i=0;i<n;i++)add({1ull<<i,b.col[i]});
        if(size!=n)throw std::runtime_error("incomplete graph basis");
    }
};
Pair at(const Basis& basis,U bits){Pair p;while(bits){p=p^basis[std::countr_zero(bits)];bits&=bits-1;}return p;}
struct Phase {
    int n,k,b;U q,rad,clear,m;
    Phase(int width,int bits):n(width),k(bits),b((27*n+32)/64),q(1),rad(~0ull),clear(mask(n)),m(mask(n-k)){
        int a=(30*n+32)/64; U bound=2*((1ull<<(n-a))-1);
        for(int j=0;j<n;j+=b){int lo=std::max(0,n-k-j);clear&=~(mask(n-j-lo)<<lo);}
        for(U trial=1;trial<=(1u<<22)&&trial<=rad/bound;trial++){
            unsigned __int128 r=trial*bound;
            for(int j=b;j<n;j+=b){
                int lo=std::max(0,n-k-j);
                U d=(trial*I1<<lo)&m;
                r+=(unsigned __int128)mask(n-j-lo)*std::min(d,(-d)&m);
            }
            if(r<rad){rad=(U)r;q=trial;}
        }
    }
    U tag(const Model& f,U x)const{return (q*I1*(f.y(x)&clear))&m;}
};
struct Pivots {
    std::array<U,64> pivot{},comb{};
    bool insert(U x,U &rep){while(x){int j=63-std::countl_zero(x);
        if(!pivot[j]){pivot[j]=x;comb[j]=rep;return true;}x^=pivot[j];rep^=comb[j];}
        return false;
    }
};
struct Split {
    Basis axes{};int k,shared=0,inner=0;
    Split(int n,int bits,const Basis& original):k(bits){
        auto top_kernel=[&](bool left){
            Pivots image;std::vector<U> free;
            for(int i=0;i<n&&int(free.size())<k;i++){U coeff=1ull<<i;
                if(!image.insert((left?original[i].l:original[i].h)&mask(n-k),coeff))free.push_back(coeff);}
            if(int(free.size())!=k)throw std::runtime_error("short projection kernel");return free;
        };
        auto h=top_kernel(false),l=top_kernel(true);
        Pivots both,ordered;std::vector<U> intersection;
        for(U v:h){U tag=0;both.insert(v,tag);}
        for(U v:l){U tag=v;if(!both.insert(v,tag))intersection.push_back(tag);}
        auto add=[&](U v){U dummy=0;if(ordered.insert(v,dummy))axes[inner++]=at(original,v);};
        for(U v:intersection)add(v);
        shared=inner;
        for(U v:h)add(v);
        for(U v:l)add(v);
        if(inner!=2*k-shared)throw std::runtime_error("invalid chart");
        int r=inner;for(int i=0;i<n;i++)add(1ull<<i);
        if(inner!=n)throw std::runtime_error("invalid complement");inner=r;
    }
};
