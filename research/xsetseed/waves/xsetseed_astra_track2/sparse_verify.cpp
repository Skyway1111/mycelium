// Enumerate a given modular differential fiber, reusing a suffix list for each carry state.
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>
using U=uint64_t;
constexpr U G=0x9E3779B97F4A7C15ULL,K=0xBF58476D1CE4E5B9ULL;
constexpr int A=30,R=4,CUT=22;
struct Arc{U raw;int next;};
struct Verifier{
    U beta,delta,D,total=0,hits=0,witness=0;
    std::vector<Arc> arcs[A][16]; std::vector<U> tails[16][16];
    bool possible[A+1][16][16]{};
    void suffix(int j,int s,int origin,U u){
        if(j==A){tails[origin][s].push_back(u);return;}
        for(auto e:arcs[j][s])suffix(j+1,e.next,origin,u|e.raw);
    }
    void prefix(int j,int s,int end,U pre){
        if(!possible[j][s][end])return;
        if(j==CUT){
            total+=tails[s][end].size();
            for(U v:tails[s][end]){
                U u=pre|v,y=(u^(u>>A))*K;
                if((y^(y+delta))==beta){hits++;witness=u;}
            }
            return;
        }
        for(auto e:arcs[j][s])prefix(j+1,e.next,end,pre|e.raw);
    }
    Verifier(U b,U d):beta(b),delta(d){
        U inv=1;for(int i=0;i<6;i++)inv*=2-K*inv;D=inv*d;
        for(int j=R;j<A;j++)for(int s=0;s<16;s++)for(int raw=0;raw<4;raw++){
            int l=raw&1,m=raw>>1;
            int h0=l+((G>>j)&1)+(s&1),h1=m+((G>>(A+j))&1)+((s>>1)&1);
            int z0=(l^m)+((D>>j)&1)+((s>>2)&1),z1=m+((D>>(A+j))&1)+((s>>3)&1);
            if(((z0^h0^h1)|(z1^h1))&1)continue;
            int next=(h0>>1)|((h1>>1)<<1)|((z0>>1)<<2)|((z1>>1)<<3);
            arcs[j][s].push_back({(U(l)<<j)|(U(m)<<(A+j)),next});
        }
        for(int s=0;s<16;s++){suffix(CUT,s,s,0);possible[A][s][s]=true;}
        for(int j=A-1;j>=R;j--)for(int s=0;s<16;s++)for(int end=0;end<16;end++)
            for(auto e:arcs[j][s])possible[j][s][end]|=possible[j+1][e.next][end];
        for(int end=0;end<16;end++)for(int raw=0;raw<4096;raw++){
            int l=raw&15,m=raw>>4&15,t=raw>>8;
            int h0=l+(G&15),h1=m+((G>>A)&15)+(end&1),h2=t+((G>>(2*A))&15)+((end>>1)&1);
            int z0=(l^m)+(D&15),z1=(m^t)+((D>>A)&15)+((end>>2)&1),z2=t+((D>>(2*A))&15)+((end>>3)&1);
            if(((z0^h0^h1)|(z1^h1^h2)|(z2^h2))&15)continue;
            int s=(h0>>4)|((h1>>4)<<1)|((z0>>4)<<2)|((z1>>4)<<3);
            prefix(R,s,end,U(l)|(U(m)<<A)|(U(t)<<(2*A)));
        }
    }
};
int main(){U b,d;while(std::cin>>b>>d){Verifier v(b,d);std::cout<<b<<" "<<d<<" "<<v.total<<" "<<v.hits<<" "<<v.witness<<"\n";}}
