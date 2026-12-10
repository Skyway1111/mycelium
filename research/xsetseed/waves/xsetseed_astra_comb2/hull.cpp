#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
using U=uint64_t;
struct Basis{
    std::array<U,64> piv{};int rank=0;
    void insert(U z){while(z){int j=std::bit_width(z)-1;if(piv[j])z^=piv[j];else{piv[j]=z;rank++;break;}}}
};
using Big=__uint128_t;
struct OutputBasis{
    std::array<Big,128> piv{};int rank=0;
    void insert(Big z){while(z){U h=U(z>>64);int j=h?63+std::bit_width(h):std::bit_width(U(z))-1;if(piv[j])z^=piv[j];else{piv[j]=z;rank++;break;}}}
};
U mix(U u){U y=(u^(u>>30))*0xbf58476d1ce4e5b9ULL;return (y^(y>>27))*0x94d049bb133111ebULL;}
int main(int argc,char**argv){
    int trial=std::stoi(argv[1]),samples=std::stoi(argv[2]);
    std::array<U,128> columns{};
    for(int i=0;i<64;i++){U l,h;std::cin>>l>>h;for(int j=0;j<64;j++){if(l>>j&1)columns[j]|=U(1)<<i;if(h>>j&1)columns[64+j]|=U(1)<<i;}}
    U tab[16][256]{};
    for(int j=0;j<16;j++)for(int z=1;z<256;z++)tab[j][z]=tab[j][z&(z-1)]^columns[j*8+std::countr_zero(unsigned(z))];
    auto syndrome=[&](U l,U h){U z=0;for(int i=0;i<8;i++){z^=tab[i][l&255]^tab[8+i][h&255];l>>=8;h>>=8;}return z;};
    std::mt19937_64 rng(123340+trial);
    for(int free:{1,2,3,4,5,6,7,8,12})for(int shape=0;shape<3;shape++){
        std::array<int,65> ur{},hr{};std::array<int,129> pair_rank{};int unknown_sum=0;
        for(int t=0;t<samples;t++){
            U fm=~U(0)<<(64-free);
            if(shape==1)fm=(U(1)<<free)-1;
            if(shape==2){
                std::array<int,64> p;std::iota(p.begin(),p.end(),0);
                std::shuffle(p.begin(),p.end(),rng);fm=0;for(int j=0;j<free;j++)fm|=U(1)<<p[j];
            }
            U u=rng()&~fm,L=mix(u),H=mix(u+0x9e3779b97f4a7c15ULL),ul=0,uh=0;
            Basis hull;OutputBasis physical;
            for(U v=fm;v;v=(v-1)&fm){
                U x=mix(u|v)^L,y=mix((u|v)+0x9e3779b97f4a7c15ULL)^H;
                ul|=x;uh|=y;if(physical.rank<128)physical.insert((Big(y)<<64)|x);if(hull.rank<64)hull.insert(syndrome(x,y));
            }
            Basis unknown;
            for(int i=0;i<64;i++){if(ul>>i&1)unknown.insert(columns[i]);if(uh>>i&1)unknown.insert(columns[64+i]);}
            pair_rank[physical.rank]++;ur[unknown.rank]++;hr[hull.rank]++;unknown_sum+=std::popcount(ul)+std::popcount(uh);
        }
        auto hist=[](auto& counts){std::cout<<"{";bool first=true;for(size_t k=0;k<counts.size();k++)if(counts[k]){std::cout<<(first?"":",")<<'"'<<k<<"\":"<<counts[k];first=false;}std::cout<<"}";};
        std::cout<<"{\"trial\":"<<trial<<",\"free\":"<<free<<",\"geometry\":\""<<(shape==0?"high":shape==1?"low":"mixed")<<"\",\"samples\":"<<samples<<",\"unknown_bits_sum\":"<<unknown_sum<<",\"unknown_rank\":";hist(ur);std::cout<<",\"hull_rank\":";hist(hr);std::cout<<",\"pair_rank\":";hist(pair_rank);std::cout<<"}\n";
    }
}
