#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>
using U=uint64_t;
constexpr U G=0x9e3779b97f4a7c15ULL,K1=0xbf58476d1ce4e5b9ULL,K2=0x94d049bb133111ebULL;
U mask(int n){return n==64?~U(0):(U(1)<<n)-1;}
U inv(U k){U v=1;for(int i=0;i<6;i++)v*=2-v*k;return v;}
U unshift(U x,int a,int n){for(int i=a;i<n;i*=2)x^=x>>i;return x;}
struct System {
    int n,k,a,b; U m,lo,t,planted; std::vector<U> cols;
    std::array<U,64> piv{},repr{}; std::vector<U> null;
    std::array<std::array<U,256>,8> lut{};
    U leaves=0,buckets=0,passed=0,checks=0;
    std::vector<U> answers, hist;
    System(int bits,int cut,U seed,std::vector<U> c):n(bits),k(cut),a((30*n+32)/64),b((27*n+32)/64),m(mask(n)),lo(mask(k)),planted(seed),cols(c),hist(n+1){
        for(int j=0;j<n;j++)for(int i=0;i<256;i++)if(i>>(j%8)&1)lut[j/8][i]^=cols[j];
        t=syndrome(seed);
        // Pack the hidden coordinates of each output consecutively.
        assert(2*(n-k)<=64);
        for(int j=0;j<2*(n-k);j++){
            U w=j<n-k?U(1)<<(j+k):cols[k+j-(n-k)], tuple=U(1)<<j;
            while(w){int p=std::bit_width(w)-1;if(!piv[p]){piv[p]=w;repr[p]=tuple;break;}w^=piv[p];tuple^=repr[p];}
            if(!w)null.push_back(tuple);
        }
    }
    U mat(U x)const{U v=0;for(int j=0;j<(n+7)/8;j++)v^=lut[j][(x>>(8*j))&255];return v;}
    U mix(U x)const{U y=((x^(x>>a))*K1)&m;return (y^(y>>b))*K2&m;}
    U undo(U x)const{return unshift((unshift(x*inv(K2)&m,b,n)*inv(K1))&m,a,n);}
    U syndrome(U u)const{return mix(u)^mat(mix((u+G)&m));}
    void cube(U fixed,U free){
        U heads=0,neutral=0;std::vector<U> dirs;
        for(int j=std::min(n,k+b);j<n;j++){
            U d=unshift(U(1)<<j,a,n);
            if(!(d&~free)){dirs.push_back(d);heads|=U(1)<<j;neutral|=d;}
        }
        U movable=free&~heads, repbits=0;
        leaves++;
        do{
            U rep=fixed|repbits; buckets++;hist[dirs.size()]++;
            U left=mix(rep)&lo,right=mix((rep+G)&m)&lo;
            U z=t^left^mat(right),tuple=0;
            while(z){int i=std::bit_width(z)-1;if(!piv[i])break;z^=piv[i];tuple^=repr[i];}
            if(!z){
                passed++;
                if(dirs.size()<=null.size()){
                    for(U j=0;j<(U(1)<<dirs.size());j++){
                        U u=rep;for(size_t i=0;i<dirs.size();i++)if((j>>i)&1)u^=dirs[i];
                        checks++;if(syndrome(u)==t)answers.push_back(u);
                    }
                }else{
                    for(U j=0;j<(U(1)<<null.size());j++){
                        U h=tuple;for(size_t i=0;i<null.size();i++)if((j>>i)&1)h^=null[i];
                        U u=undo(left|((h&mask(n-k))<<k));U delta=u^rep;
                        for(auto it=dirs.rbegin();it!=dirs.rend();it++)if(delta&(U(1)<<(std::bit_width(*it)-1)))delta^=*it;
                        checks++;
                        if(!delta && mix((u+G)&m)==(right|((h>>(n-k))<<k)))answers.push_back(u);
                    }
                }
            }
            repbits=(repbits-movable)&movable;
        }while(repbits);
    }
    void walk(int i,int carry,U fixed,U free){
        if(i==n-1){cube(fixed,free|(U(1)<<i));return;}
        int g=(G>>i)&1;U bit=U(1)<<i;
        if(g==carry){walk(i+1,g,fixed,free|bit);return;}
        walk(i+1,0,fixed,free);walk(i+1,1,fixed|bit,free);
    }
};
int main(){
    int n,k;U seed;
    while(std::cin>>n>>k>>seed){
        std::vector<U> c(n);for(auto& w:c)std::cin>>w;
        System s(n,k,seed,c);
        auto a=std::chrono::steady_clock::now();s.walk(0,0,0,0);
        auto b=std::chrono::steady_clock::now(); std::vector<U> brute;
        for(U u=0;u<=s.m;u++)if(s.syndrome(u)==s.t)brute.push_back(u);
        auto end=std::chrono::steady_clock::now();
        std::sort(s.answers.begin(),s.answers.end());assert(s.answers==brute);
        std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"seed\":"<<seed<<",\"target\":"<<s.t<<",\"cubes\":"<<s.leaves<<",\"buckets\":"<<s.buckets<<",\"passed\":"<<s.passed<<",\"checks\":"<<s.checks<<",\"solutions\":[";
        for(size_t i=0;i<brute.size();i++)std::cout<<(i?",":"")<<brute[i];
        std::cout<<"],\"group_sec\":"<<std::chrono::duration<double>(b-a).count()<<",\"direct_sec\":"<<std::chrono::duration<double>(end-b).count()<<"}\n";
    }
}
