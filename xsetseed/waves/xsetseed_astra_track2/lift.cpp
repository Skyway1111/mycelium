// Exact output-prefix lifting with an exact attainable-pair dictionary, including preprocessing cost.
#include <algorithm>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>
using U=uint64_t;
constexpr U K1=0xBF58476D1CE4E5B9ULL,K2=0x94D049BB133111EBULL,G=0x9E3779B97F4A7C15ULL;
struct Record {U key; uint32_t u;};
struct Equation {U bits=0;int rhs=0;};
struct Lift {
    int n,a,b; U mask;std::vector<Record> records;std::vector<Equation> eq;
    std::vector<U> visited,live,answers,brute;U lut[8][256]{};
    double build,search;
    U mix(U u)const{U y=((u^(u>>a))*K1)&mask;return ((y^(y>>b))*K2)&mask;}
    U pack(U x,U y)const{
        U v=x|(y<<n),key=0;
        for(int i=0;8*i<2*n;i++)key|=lut[i][v>>(8*i)&255];
        return key;
    }
    void node(int p,U prefix,int lo,int hi){
        visited[p]++;
        if(p){
            int i=2*(n-p);
            for(int bit=i;bit<i+2;bit++)if((std::popcount(records[lo].key&eq[bit].bits)&1)!=eq[bit].rhs)return;
        }
        live[p]++;
        if(p==n){assert(hi==lo+1);answers.push_back(records[lo].u);return;}
        int cut=lo,shift=2*(n-p-1);
        for(int child=0;child<4 && cut<hi;child++){
            U key=prefix|(U(child)<<shift);
            int end=child==3?hi:int(std::lower_bound(records.begin()+cut,records.begin()+hi,key+(U(1)<<shift),
                    [](Record r,U k){return r.key<k;})-records.begin());
            if(cut<end)node(p+1,key,cut,end);
            cut=end;
        }
    }
    Lift(int width,U t,const std::vector<U>& rows):n(width),a((30*n+32)/64),b((27*n+32)/64),mask((U(1)<<n)-1),
            eq(2*n),visited(n+1),live(n+1){
        for(int i=0;i<2*n;i++)for(int v=0;v<256;v++)if((v>>(i%8))&1){
            int j=i%n,side=i/n;
            lut[i/8][v]|=U(1)<<(2*(n-1-j)+side);
        }
        for(int i=0;i<n;i++){
            U k=pack(rows[i]&mask,rows[i]>>n);int rhs=t>>i&1;
            for(;;){
                assert(k);
                int z=std::countr_zero(k);
                if(!eq[z].bits){eq[z]={k,rhs};break;}
                k^=eq[z].bits;rhs^=eq[z].rhs;
            }
        }
        auto start=std::chrono::steady_clock::now();
        records.reserve(mask+1);
        for(U u=0;u<=mask;u++){
            U x=mix(u),y=mix((u+G)&mask);
            records.push_back({pack(x,y),uint32_t(u)});
            // Independent row-by-row brute verifier, normally rejects on its first two rows.
            U z=x|(y<<n);bool good=true;
            for(int i=0;i<n && good;i++)good=(std::popcount(z&rows[i])&1)==int(t>>i&1);
            if(good)brute.push_back(u);
        }
        std::sort(records.begin(),records.end(),[](auto x,auto y){return x.key<y.key;});
        auto ready=std::chrono::steady_clock::now();node(0,0,0,records.size());
        auto done=std::chrono::steady_clock::now();std::sort(answers.begin(),answers.end());assert(answers==brute);
        build=std::chrono::duration<double>(ready-start).count();search=std::chrono::duration<double>(done-ready).count();
    }
};
void arr(const std::vector<U>& a){std::cout<<"[";for(size_t i=0;i<a.size();i++)std::cout<<(i?",":"")<<a[i];std::cout<<"]";}
int main(){
    int n;U t;
    while(std::cin>>n>>t){
        std::vector<U> rows(n);for(U& r:rows)std::cin>>r;
        Lift l(n,t,rows);
        std::cout<<"{\"n\":"<<n<<",\"lookup_build_with_verifier_s\":"<<l.build<<",\"lift_s\":"<<l.search<<",\"visited\":";
        arr(l.visited);std::cout<<",\"live\":";arr(l.live);std::cout<<",\"solutions\":";arr(l.answers);std::cout<<"}\n";
    }
}
