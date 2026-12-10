// Exhaust low weights using a contiguous SIMD table for the final three positions.
// Sharding partitions the first two selected positions, independently on each systematic side.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <string>
#include <vector>
using U=uint64_t;
struct Term{U select,code;};
U g[64];std::vector<U> sel,code;int offset0[65],part,parts,n,cap,side;
void hit(U s,U v){
    if(side)std::cout<<std::hex<<s<<" "<<v<<"\n";
    else std::cout<<std::hex<<v<<" "<<s<<"\n";
}
void extend(int start,int left,int w,U s,U v){
    if(left==3){
        int begin=offset0[start],end=offset0[n];
        auto curr=_mm512_set1_epi64(v),lim=_mm512_set1_epi64(cap-w);
        for(int i=begin;i<end;i+=8){
            auto vv=_mm512_xor_si512(curr,_mm512_loadu_si512(&code[i]));
            unsigned ok=_mm512_cmple_epu64_mask(_mm512_popcnt_epi64(vv),lim);
            if(ok){ok&=(1u<<std::min(8,end-i))-1;while(ok){int a=i+std::countr_zero(ok);ok&=ok-1;hit(s|sel[a],v^code[a]);}}
        }
        return;
    }
    if(!left){if(std::popcount(v)+w<=cap)hit(s,v);return;}
    for(int j=start;j<=n-left;j++)extend(j+1,left-1,w,s|(U(1)<<j),v^g[j]);
}
int main(int argc,char**argv){
    if(argc!=5)return 2;
    n=std::stoi(argv[1]);cap=std::stoi(argv[2]);part=std::stoi(argv[3]);parts=std::stoi(argv[4]);
    std::ifstream f("matrix"+std::to_string(n)+".txt");
    for(side=0;side<2;side++){
        for(int j=0;j<n;j++)f>>std::hex>>g[j];
        sel.clear();code.clear();
        for(int i=0;i<n;i++){offset0[i]=code.size();for(int j=i+1;j<n;j++)for(int k=j+1;k<n;k++){
            sel.push_back((U(1)<<i)|(U(1)<<j)|(U(1)<<k));code.push_back(g[i]^g[j]^g[k]);
        }}
        offset0[n]=code.size();code.resize(code.size()+8);
        for(int w=1;w<=cap/2;w++){
            if(w<5){if(!part)extend(0,w,w,0,0);continue;}
            for(int i=0;i<=n-w;i++)for(int j=i+1;j<=n-w+1;j++){
                if((19*i+j)%parts!=part)continue;
                extend(j+1,w-2,w,(U(1)<<i)|(U(1)<<j),g[i]^g[j]);
            }
        }
    }
}
