// Certified low-weight list using two disjoint information sets, plus randomized Stern trials.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <vector>
using U=uint64_t;
struct Word {
    U l,h;
    auto operator<=>(const Word&) const = default;
};
using Clock=std::chrono::steady_clock;
std::array<U,64> g[2];
int n,bound;
std::set<Word> hits;
void insert(int side,U s,U v) { hits.insert(side==0?Word{s,v}:Word{v,s}); }
void leaf(int side,int start,int w,U s,U v) {
    const auto &rows=g[side];
    auto val=_mm512_set1_epi64(v), threshold=_mm512_set1_epi64(bound-w);
    for(int j=start;j<n;){
        int begin=j&~7;
        unsigned valid=(255U<<(j-begin)) & ((1U<<std::min(8,n-begin))-1);
        auto z=_mm512_xor_si512(val,_mm512_loadu_si512(&rows[begin]));
        unsigned m=_mm512_mask_cmple_epu64_mask(valid,_mm512_popcnt_epi64(z),threshold);
        while(m){int bit=begin+std::countr_zero(m); m&=m-1; insert(side,s|(U(1)<<bit),v^rows[bit]);}
        j=begin+8;
    }
}
void choose(int side,int start,int left,int w,U s,U v){
    if(left==1){leaf(side,start,w,s,v);return;}
    for(int j=start;j<=n-left;j++)
        choose(side,j+1,left-1,w,s|(U(1)<<j),v^g[side][j]);
}
void exact(){
    for(int side=0;side<2;side++)
        for(int w=1;w<=bound/2;w++) choose(side,0,w,w,0,0);
}
void toys(){
    U s=0,v=0;
    for(U i=1;i<(U(1)<<n);i++){
        int j=std::countr_zero(i);s^=U(1)<<j;v^=g[0][j];
        if(std::popcount(s)+std::popcount(v)<=bound) insert(0,s,v);
    }
}
bool coord(Word z,int j){return (j<64?z.l>>j:z.h>>(j-64))&1;}
Word add(Word a,Word b){return {a.l^b.l,a.h^b.h};}
struct Entry{Word z;unsigned tag;};
void stern(int trials) {
    std::mt19937_64 rng(27651);
    std::array<int,128> perm;
    for(int j=0;j<128;j++)perm[j]=j;
    for(int rep=0;rep<trials;rep++){
        Word rows[64];
        for(int i=0;i<64;i++)rows[i]={U(1)<<i,g[0][i]};
        std::shuffle(perm.begin(),perm.end(),rng);
        int piv=0,used=0;
        while(piv<64){
            int j=perm[used++],p=piv;while(p<64&&!coord(rows[p],j))p++;
            if(p==64)continue;
            std::swap(rows[p],rows[piv]);
            for(int i=0;i<64;i++)if(i!=piv&&coord(rows[i],j))rows[i]=add(rows[i],rows[piv]);
            piv++;
        }
        if(used+9>128)continue;
        unsigned tag[64]={};
        for(int i=0;i<64;i++)for(int j=0;j<9;j++)tag[i]|=coord(rows[i],perm[used+j])<<j;
        std::array<std::vector<Word>,512> lists;
        for(int side=0;side<2;side++){
            int first=side*32;
            for(int i=first;i<first+32;i++)for(int j=i+1;j<first+32;j++)
            for(int k=j+1;k<first+32;k++){
                Word a=add(add(rows[i],rows[j]),rows[k]);
                unsigned sig=tag[i]^tag[j]^tag[k];
                if(!side){lists[sig].push_back(a);continue;}
                for(Word b:lists[sig]){
                    auto z=add(a,b);
                    if(std::popcount(z.l)+std::popcount(z.h)<=bound)hits.insert(z);
                }
            }
        }
    }
}
int main(int argc,char**argv){
    if(argc!=5)return 2;
    std::string mode=argv[1];n=std::stoi(argv[2]);bound=std::stoi(argv[3]);
    std::ifstream in("matrix"+std::to_string(n)+".txt");for(int s=0;s<2;s++)for(int i=0;i<n;i++)in>>std::hex>>g[s][i];
    if(!in)return 1;
    auto start=Clock::now();
    if(mode=="exact")exact();else if(mode=="toy"&&n<=24)toys();else if(mode=="stern"&&n==64)stern(std::stoi(argv[4]));else return 2;
    std::cerr<<mode<<" n="<<n<<" bound="<<bound<<" hits="<<hits.size()<<" seconds="<<std::chrono::duration<double>(Clock::now()-start).count()<<"\n";
    for(auto [l,h]:hits)std::cout<<std::hex<<h<<" "<<l<<"\n";
}
