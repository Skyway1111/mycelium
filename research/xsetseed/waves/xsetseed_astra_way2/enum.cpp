// Exact seed scan, algebraic co-set enumeration, carry-cone branching and slice timings.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using U=uint64_t;
constexpr U K1=0xbf58476d1ce4e5b9ULL,K2=0x94d049bb133111ebULL,G=0x9e3779b97f4a7c15ULL;
U inv(U k){U v=k;for(int i=0;i<6;i++)v*=2-v*k;return v;}
const U IK1=inv(K1),IK2=inv(K2);
int n,a,b;U mask;
U mix(U x){U z=((x^(x>>a))*K1)&mask;return ((z^(z>>b))*K2)&mask;}
U unshift(U x,int j){for(;j<n;j*=2)x^=x>>j;return x;}
U unmix(U x){return unshift(unshift((x*IK2)&mask,b)*IK1&mask,a);}
struct Pred{
    int k;unsigned t;
    std::vector<std::pair<U,U>> r;
    unsigned left[8][256]{},right[8][256]{};
    void read(std::istream& in){
        for(int j=0;j<k;j++){U l,h;in>>l>>h;r.emplace_back(l,h);}
        for(int i=0;i<(n+7)/8;i++)for(int j=1;j<256;j++)
            for(int p=0;p<k;p++){
                left[i][j]|=(std::popcount(r[p].first&(U(j)<<(8*i)))&1)<<p;
                right[i][j]|=(std::popcount(r[p].second&(U(j)<<(8*i)))&1)<<p;
            }
    }
    unsigned right_synd(U h)const{
        unsigned z=0;for(int i=0;i<(n+7)/8;i++,h>>=8)z^=right[i][h&255];return z;
    }
    bool match(U l,U h)const{
        unsigned z=t;for(int i=0;i<(n+7)/8;i++,l>>=8,h>>=8)z^=left[i][l&255]^right[i][h&255];return !z;
    }
};
struct Count{std::vector<U>* members=nullptr;U visits=0,probes=0,solutions=0,sum=0,xorhash=0;
    void take(U u){if(members){U b=U(1)<<(u%64);U& v=(*members)[u/64];if(v&b)std::abort();v|=b;}solutions++;sum+=u;xorhash^=u;}
};
struct Level{int d;Pred f;};
void visit(const std::vector<Level>& levels,size_t i,int fixed,U low,Count& c){
    const auto& [d,p]=levels[i];U limit=U(1)<<(d-fixed);
    for(U z=0;z<limit;z++){
        U u=(z<<fixed)|low;
        if(d==n)c.visits++;else c.probes++;
        if(!p.match(mix(u),mix((u+G)&mask)))continue;
        if(i+1<levels.size()){visit(levels,i+1,d,u,c);continue;}
        if(d==n){c.take(u);continue;}
        for(U h=0;h<(U(1)<<(n-d));h++){c.visits++;c.take(u|(h<<d));}
    }
}
int main(int argc,char**argv){
    if(argc<2||argc>4)return 2;bool verify=argc>=3&&std::string(argv[2])=="verify";
    n=std::stoi(argv[1]);mask=n==64?~U(0):(U(1)<<n)-1;a=(30*n+32)/64;b=(27*n+32)/64;
    std::ifstream in(argc==4?argv[3]:"design"+std::to_string(n)+".txt");
    std::string kind;int k;unsigned target;
    while(in>>kind>>k>>target){
        Pred p{k,target,{}};p.read(in);int q;in>>q;std::vector<Level> levels;
        for(int j=0;j<q;j++){int d,fk;unsigned ft;in>>d>>fk>>ft;Level level{d,Pred{fk,ft,{}}};level.f.read(in);levels.push_back(level);}
        std::vector<U> basis(n);for(U& x:basis)in>>x;
        auto start=std::chrono::steady_clock::now();
        auto line=[&](std::string method,const Count& c){auto end=std::chrono::steady_clock::now();
            std::cout<<n<<' '<<kind<<' '<<k<<' '<<method<<' '<<c.visits<<' '<<c.probes<<' '<<c.solutions<<' '<<c.sum<<' '<<c.xorhash<<' '<<std::chrono::duration<double>(end-start).count()<<'\n';start=std::chrono::steady_clock::now();};
        U size=U(1)<<(n==64?20:n);
        U offset=n==64?0x4aa55aa587300000ULL:0;
        std::vector<U> truth,seen;
        if(verify&&n<64){truth.resize(size/64);seen.resize(size/64);}
        Count c;if(!truth.empty())c.members=&truth;
        for(U i=0;i<size;i++){U u=i+offset;c.visits++;if(p.match(mix(u),mix((u+G)&mask)))c.take(u);}
        line("scan",c);
        if(n<64){Count tree;if(!seen.empty())tree.members=&seen;visit(levels,0,0,0,tree);line("rawtree",tree);
            if(seen!=truth)return 5;std::fill(seen.begin(),seen.end(),0);
            if(tree.solutions!=c.solutions||tree.sum!=c.sum||tree.xorhash!=c.xorhash)return 3;}
        Count gray;if(!seen.empty())gray.members=&seen;U x=0,oldsynd=0;
        // Combined Gray traversal of free coordinates and syndrome coordinates.
        for(U i=0;i<size;i++){
            if(i){int j=std::countr_zero(i);x^=basis[j];if(j>=n-k)oldsynd^=U(1)<<(j-(n-k));}
            U u=unmix(x);gray.visits++;
            if((p.right_synd(mix((u+G)&mask))^oldsynd)==target)gray.take(u);
        }
        line("coset",gray);
        if(seen!=truth)return 6;
        if(n<64&&(gray.solutions!=c.solutions||gray.sum!=c.sum||gray.xorhash!=c.xorhash))return 4;
    }
}
