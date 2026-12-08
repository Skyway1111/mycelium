#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <immintrin.h>
#include <iostream>
#include <vector>
using namespace std;
using U=uint64_t;
using V=__m512i;
constexpr U A=0xBF58476D1CE4E5B9, B=0x94D049BB133111EB, G=0x9E3779B97F4A7C15;
using Clock=chrono::steady_clock;
double now(){return chrono::duration<double>(Clock::now().time_since_epoch()).count();}
V vv(U a){return _mm512_set1_epi64(a);}
V mixv(V x){
    x=_mm512_mullo_epi64(x^_mm512_srli_epi64(x,30),vv(A));
    return _mm512_mullo_epi64(x^_mm512_srli_epi64(x,27),vv(B));
}
struct Masks {U lo[16],hi[16];};
template<bool emit> U run(U base,U N,const Masks& m, vector<U>& table,int c) {
    U passed=0;
    for(U z=0;z<N;z+=64) {
        U words[16]{};
        for(int g=0;g<64;g+=8){
            V u=_mm512_add_epi64(vv(base+z+g),_mm512_set_epi64(7,6,5,4,3,2,1,0));
            V l=mixv(u),h=mixv(_mm512_add_epi64(u,vv(G)));
            unsigned active=255;
            for(int i=0;i<c;i++){
                V p=_mm512_popcnt_epi64((l&vv(m.lo[i]))^(h&vv(m.hi[i])));
                unsigned mask=_mm512_test_epi64_mask(p,vv(1));
                if constexpr(emit) words[i]|=U(mask)<<g;
                active &= ~mask;
                if constexpr(!emit) if(!active) break;
            }
            passed+=popcount(active);
        }
        if constexpr(emit) copy(words,words+c,table.begin()+z/64*c);
    }
    return passed;
}
void zeta(vector<U>& v,int k,int c) {
    constexpr U masks[]={0xaaaaaaaaaaaaaaaa,0xcccccccccccccccc,0xf0f0f0f0f0f0f0f0,
                         0xff00ff00ff00ff00,0xffff0000ffff0000,0xffffffff00000000};
    for(U& a:v) for(int j=0;j<6;j++) a^=(a<<(1<<j))&masks[j];
    for(int j=6;j<k;j++){
        size_t h=(size_t{1}<<(j-6))*c;
        for(size_t i=0;i<v.size();i+=2*h)
            for(size_t t=0;t<h;t++) v[i+h+t]^=v[i+t];
    }
}
U matches(const vector<U>& v,int c){
    U total=0;
    for(size_t i=0;i<v.size();i+=c) {
        U mask=0;
        for(int j=0;j<c;j++) mask|=v[i+j];
        total+=popcount(~mask);
    }
    return total;
}
int main(int argc,char**argv){
    if(argc!=3) return 2;
    int k=atoi(argv[1]), c=atoi(argv[2]); if(k<6||k>30||(c!=1&&c!=16)) return 2;
    Masks m;
    for(int j=0;j<16;j++) if(!(cin>>hex>>m.lo[j]>>m.hi[j])) return 2;
    U N=U{1}<<k,base=0x3ca692d380000000;
    vector<U> data(N/64*c);
    double d=now(); U pass=run<false>(base,N,m,data,c);double direct=now()-d;
    d=now(); U pass2=run<true>(base,N,m,data,c); double truth=now()-d;
    d=now(); zeta(data,k,c);double build=now()-d;
    U monomials=0;int degree=0;U witness=0;
    for(U b=0;b<N/64;b++){
        U v=data[b*c]; monomials+=popcount(v);
        if(!v) continue;
        // Only inspect suffix weights which could increase the current maximum.
        int high=popcount(b); if(high+6<=degree) continue;
        while(v){
            int j=countr_zero(v);
            if(high+popcount(unsigned(j))>degree){degree=high+popcount(unsigned(j));witness=(b<<6)+j;}
            v&=v-1;
        }
    }
    d=now(); zeta(data,k,c); double eval=now()-d;
    d=now(); U pass3=matches(data,c);double counttime=now()-d;
    if(pass!=pass2||pass!=pass3) return 3;
    cout<<"{\"k\":"<<k<<",\"c\":"<<c<<",\"base\":"<<base<<",\"passes\":"<<pass<<",\"direct_s\":"<<direct
        <<",\"truth_s\":"<<truth<<",\"interpolate_s\":"<<build<<",\"evaluate_s\":"<<eval
        <<",\"match_s\":"<<counttime<<",\"first_row_monomials\":"<<monomials<<",\"first_row_degree\":"<<degree
        <<",\"nonzero_witness_mask\":"<<witness<<",\"bytes\":"<<data.size()*8<<"}\n";
}

