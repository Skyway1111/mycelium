// Fourier blocks of the translated-XOR collision matrix, with modular rank certificates.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using U=uint32_t;
using W=uint64_t;
U power(U a,U b,U p){
    U x=1;
    while(b){if(b&1) x=W(x)*a%p; a=W(a)*a%p;b>>=1;}
    return x;
}
bool prime(U n){for(U j=3;W(j)*j<=n;j+=2) if(n%j==0) return false; return true;}
struct Fourier {
    int m;
    U p;
    std::vector<U> roots;
    Fourier(int m,U p):m(m),p(p),roots(m,1){
        U w=1;
        for(U j=2;power(w,m/2,p)==1;++j) w=power(j,(p-1)/m,p);
        for(int i=1;i<m;++i) roots[i]=W(roots[i-1])*w%p;
    }
    void transform(U* a,int stride) const {
        for(int i=1,j=0;i<m;++i){
            int b=m>>1;
            while(j&b){j^=b;b>>=1;}
            j^=b;
            if(i<j) std::swap(a[i*stride],a[j*stride]);
        }
        for(int len=2;len<=m;len*=2) for(int s=0;s<m;s+=len) for(int i=0;i<len/2;++i){
            U& lo=a[(s+i)*stride];U& hi=a[(s+i+len/2)*stride];
            U u=lo,v=W(hi)*roots[i*(m/len)]%p;
            lo=u+v>=p?u+v-p:u+v;
            hi=u>=v?u-v:u+p-v;
        }
    }
};
int rank(std::vector<U>& t,int h,U p){
    int r=0;
    for(int j=0;j<h && r<h;++j){
        int k=r;while(k<h && !t[k*h+j]) ++k;
        if(k==h)continue;
        for(int i=j;i<h;++i) std::swap(t[r*h+i],t[k*h+i]);
        U inv=power(t[r*h+j],p-2,p);
        for(int l=r+1;l<h;++l) if(t[l*h+j]){
            U factor=W(t[l*h+j])*inv%p;
            for(int i=j+1;i<h;++i){
                U delta=W(factor)*t[r*h+i]%p, &v=t[l*h+i];
                v=v>=delta?v-delta:v+p-delta;
            }
        }
        ++r;
    }
    return r;
}
int main(int argc,char** argv){
    int r=argc==2?std::stoi(argv[1]):2;
    if(r<1 || r>6) return 1;
    int m=1<<r,h=m/2;
    std::vector<W> rows(h*h*m);
    W entries=0;
    for(int g=0;g<h;++g) for(int e=0;e<h;++e) for(int a=0;a<m;++a){
        W bits=0;
        for(int z=0;z<m;++z) bits|=W(1)<<(((z^g)-(((z+a)&(m-1))^e))&(m-1));
        rows[(g*h+e)*m+a]=bits; entries+=std::popcount(bits);
    }
    std::vector<int> ranks(m*m,-1);
    int primes=0;
    // Every Fourier minor has cyclotomic coefficients below 2^(h*(2r+ceil(log2(h)/2))).
    int bitbound=h*(2*r+(r/2));
    for(U p=(1u<<28)+1;primes*28<=bitbound+1;p+=64){
        if(!prime(p))continue;
        ++primes;
        Fourier fft(m,p);
        std::vector<U> blocks(m*m*h*h),plane(m*m),tmp(h*h);
        for(int g=0;g<h;++g) for(int e=0;e<h;++e){
            for(int a=0;a<m;++a){
                W bits=rows[(g*h+e)*m+a];
                for(int b=0;b<m;++b) plane[a*m+b]=(bits>>b)&1;
                fft.transform(plane.data()+a*m,1);
            }
            for(int b=0;b<m;++b) fft.transform(plane.data()+b,m);
            for(int f=0;f<m*m;++f) blocks[f*h*h+g*h+e]=plane[f];
        }
        for(int f=0;f<m*m;++f){
            std::copy_n(blocks.begin()+f*h*h,h*h,tmp.begin());
            int got=rank(tmp,h,p);
            if(ranks[f]<0)ranks[f]=got;
            if(ranks[f]!=got) throw std::runtime_error("unequal modular ranks; revise upper certificate");
        }
    }
    W total=0;for(int x:ranks)total+=x;
    // Galois-compatible ranks make all conjugates of every oversized minor vanish mod each prime.
    for(int a=0;a<m;++a) for(int b=0;b<m;++b) for(int j=1;j<m;j+=2)
        if(ranks[a*m+b]!=ranks[(j*a%m)*m+j*b%m]) throw std::runtime_error("inconsistent orbit");
    std::cout<<"{\"r\":"<<r<<",\"edges\":"<<4*W(m)*m*entries<<",\"ordered_pairs\":"<<(W(1)<<(6*r))
        <<",\"real_rank\":"<<total<<",\"primes\":"<<primes<<"}\n";
}
