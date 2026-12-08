// Exact nonexistence certificate once the derivative-variation vectors span 64 dimensions.
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
using U=uint64_t;
constexpr U A=0xbf58476d1ce4e5b9ULL,B=0x94d049bb133111ebULL,G=0x9e3779b97f4a7c15ULL;
U rng=0xd50938b9c13124faULL;
U random_word(){U y=(rng+=G);y=(y^(y>>30))*A;y=(y^(y>>27))*B;return y^(y>>31);}
U inverse(U k){U v=k;for(int i=0;i<6;i++)v*=2-v*k;return v;}
const U ia=inverse(A),ib=inverse(B);
U f(U u){U y=(u^(u>>30))*A;return (y^(y>>27))*B;}
U yu(U y){U v=y*ia;return v^(v>>30)^(v>>60);}
U xu(U x){U w=x*ib;return yu(w^(w>>27)^(w>>54));}
U tab[8][256];
U project(U l,U h){for(int i=0;i<8;i++,h>>=8)l^=tab[i][h&255];return l;}
template<int ch> U image(U z){
    if constexpr(ch==1)return f(xu(z)+G);
    if constexpr(ch==2)return f(xu(z)-G);
    U u=ch==3?yu(z):z;return project(f(u),f(u+G));
}
template<int ch> int certify(U d){
    U basis[64]{};int dim=0;
    U origin=image<ch>(0)^image<ch>(d);
    for(int j=0;j<256&&dim<64;j++){
        U x=random_word(),z=image<ch>(x)^image<ch>(x^d)^origin;
        while(z){int h=63-std::countl_zero(z);if(!basis[h]){basis[h]=z;dim++;break;}z^=basis[h];}
    }
    return dim;
}
template<int ch> void work(int w,int left,int lo,U d,std::array<int,65>& hist){
    if(!left){hist[certify<ch>(d)]++;return;}
    for(int i=lo;i<=64-left;i++)work<ch>(w,left-1,i+1,d|(U(1)<<i),hist);
}
template<int ch> void run(int max_w){
    for(int w=1;w<=max_w;w++){
        std::array<int,65> hist{};work<ch>(w,w,0,0,hist);
        for(int r=0;r<=64;r++)if(hist[r])std::cout<<ch<<" "<<w<<" "<<r<<" "<<hist[r]<<std::endl;
    }
}
int main(int argc,char**argv){
    if(argc!=2)return 2;
    std::ifstream in("matrix64.txt");U row[64];for(auto &r:row)in>>std::hex>>r;
    for(int j=0;j<8;j++)for(int i=0;i<256;i++)for(int r=0;r<64;r++)tab[j][i]|=U(std::popcount(row[r]&(U(i)<<(8*j)))&1)<<r;
    int w=std::stoi(argv[1]);run<0>(w);run<1>(w);run<2>(w);run<3>(w);
}
