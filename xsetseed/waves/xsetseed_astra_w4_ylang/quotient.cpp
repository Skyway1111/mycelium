#include "../xsetseed_astra_w3_wbridge/chart.hpp"
#include <immintrin.h>
#include <iostream>
struct Quotient {
    std::array<U,64> basis{};
    U projection, retained;
    int rank=0;
    Quotient(Model f,int k,int digits):projection(mask(digits)),retained(projection) {
        for(int j=f.n-k;j<f.n;++j) {
            U v=f.unshift(U(1)<<j,f.b)&projection;
            while(v) {
                int b=63-std::countl_zero(v);
                if(!basis[b]) {basis[b]=v; retained^=U(1)<<b;++rank;break;}
                v^=basis[b];
            }
        }
    }
    U key(U y)const {
        y&=projection;
        for(U v=projection^retained;v;) {
            int b=63-std::countl_zero(v);
            if(y>>b&1) y^=basis[b];
            v^=U(1)<<b;
        }
        return _pext_u64(y,retained);
    }
};
int main(int argc,char**argv) {
    if(argc!=6) return 2;
    int n=std::atoi(argv[1]),kL=std::atoi(argv[2]),kH=std::atoi(argv[3]);
    int q=std::atoi(argv[4]),bits=std::atoi(argv[5]);Model f(n);int p=f.a+q;
    if(p>n||q<0||bits>28||bits>n||n<12||n>64||kL<1||kH<1) return 2;
    Quotient l(f,kL,p),h(f,kH,q);
    int effective=p+q-l.rank-h.rank;
    if(effective>62) return 2;
    std::vector<U> bitmap;
    if(effective<34) bitmap.resize(((U(1)<<effective)+63)/64);
    U rng=7727,base=bits==n?0:randword(rng),freq=0;
    for(U z=0;z<(U(1)<<bits);++z) {
        U u=(base^z)&f.m, v=(u+G)&f.m;
        U yl=((u^(u>>f.a))*K1)&f.m,yh=((v^(v>>f.a))*K1)&f.m;
        U key=l.key(yl)<<(q-h.rank) | h.key(yh);
        if(!bitmap.empty()) bitmap[key>>6]|=U(1)<<(key&63);
        if((z&127)==0) {
            U anchorL=f.unshift((f.f(u)*I2)&mask(n-kL),f.b);
            U anchorH=f.unshift((f.f(v)*I2)&mask(n-kH),f.b);
            if(l.key(anchorL)!=l.key(yl)||h.key(anchorH)!=h.key(yh)) return 1;
            for(int j=0;j<3;++j) {
                U w=((f.f(u)*I2)&mask(n-kL))|((randword(rng)&mask(kL))<<(n-kL));
                if(l.key(f.unshift(w,f.b))!=l.key(yl)) return 1;
            }
        }
    }
    for(U v:bitmap) freq+=std::popcount(v);
    std::cout<<"{\"n\":"<<n<<",\"kL\":"<<kL<<",\"kH\":"<<kH<<",\"p\":"<<p<<",\"q\":"<<q
             <<",\"rankL\":"<<l.rank<<",\"rankH\":"<<h.rank<<",\"effective\":"<<effective
             <<",\"seed_bits\":"<<bits<<",\"distinct\":"<<(bitmap.empty()?"null":std::to_string(freq))<<"}\n";
}
