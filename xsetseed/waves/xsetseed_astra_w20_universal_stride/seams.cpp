// All stride patterns admitting an affine upper carry state and sufficiently sparse lower exception.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
using U=std::uint64_t;using V=std::array<U,16>;
unsigned trans[4][16][4]{}, options[16][4]{};int threshold[17][17]{},stop,maxcut;
void visit(int k,unsigned s,unsigned t,const V& v){
    if(k>=1){
        U E[4]{};
        for(unsigned q=1;q<16;++q)if(v[q])for(int c=0;c<4;++c)E[c]+=v[q]*options[q][c];
        for(int L=std::max(6,k+2);L<=stop;++L){
            if(!threshold[L][k])continue;
            unsigned width=L-k,mod=(1u<<width)-1;
            for(unsigned c=0;c<4;++c)if(E[c]<=unsigned(threshold[L][k])){
                for(unsigned u=0;u<4;++u)for(unsigned w=(u&1);w<4;w+=2){
                    unsigned hi=((u<<(width-2))-(c&1))&mod,hj=((w<<(width-2))-(c>>1))&mod;
                    std::cout<<L<<' '<<(s|(hi<<k))<<' '<<(t|(hj<<k))<<' '<<k<<' '<<c<<' '<<E[c]<<'\n';
                }
            }
        }
    }
    if(k==maxcut)return;
    for(unsigned g=0;g<4;++g){V next{};for(unsigned q=1;q<16;++q)if(v[q])for(auto z:trans[g][q])next[z]+=v[q];visit(k+1,s|((g&1)<<k),t|((g>>1)<<k),next);}
}
int main(int argc,char** argv){
    stop=argc>1?std::atoi(argv[1]):16;if(stop<6||stop>16)return 1;
    for(int g=0;g<4;++g)for(int q=1;q<16;++q)for(int c=0;c<4;++c)if(q>>c&1)for(int x:{0,1})for(int y:{0,1}){
        int u=x+(g&1)+(c&1),v=y+(g>>1)+(c>>1); trans[g][q][2*(x^y)+((u^v)&1)]|=1<<((u>>1)|((v>>1)<<1));
    }
    for(int q=1;q<16;++q)for(int c=0;c<4;++c){int z=q&~(1<<c);options[q][c]=2*(int(bool(z&9))+int(bool(z&6)));}
    for(int L=6;L<=stop;++L)for(int k=1;k<=L-2;++k){
        int count;if(!(std::cin>>count))return 2;
        if(count>=(1<<(k+1))){threshold[L][k]=count;maxcut=std::max(maxcut,k);}
    }
    V start{};start[15]=1;visit(0,0,0,start);
}
