// Simultaneous binary-linear relabelings and independent translates of the six-bit dual support.
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using Word=std::uint64_t;
using Rows=std::array<Word,64>;
constexpr Word one=1;

std::vector<int> symbols(Word w){
    std::vector<int> result;
    while(w){result.push_back(std::countr_zero(w));w&=w-1;}
    return result;
}
bool add(std::array<int,6>& pivots,int v){
    while(v){
        int j=std::bit_width(unsigned(v))-1;
        if(!pivots[j]){pivots[j]=v;return true;}
        v^=pivots[j];
    }
    return false;
}
bool embedded(const Rows& diff,Word both){
    if(std::popcount(both)<7)return false;
    auto common=symbols(both);
    for(int l=1;l<64;++l){
        Word half[2]={~Word(0),~Word(0)};
        for(int x=0;x<64;++x)half[std::popcount(unsigned(l&x))&1]&=diff[x];
        for(int e:common){
            std::vector<int> choices;
            for(int u:common)if(std::popcount(unsigned(l&(u^e)))&1)choices.push_back(u^e);
            if(choices.size()<6)continue;
            for(int p:{0,1})for(int first:choices){
                std::array<int,6> pivots{};add(pivots,first);
                std::vector<int> basis{first};
                for(int v:choices)if((half[p]>>(e^v^first)&1) && add(pivots,v))basis.push_back(v);
                if(basis.size()!=6)continue;
                int shift=(p?0:(l&-l));
                for(int g=0;g<64;++g){
                    int x=shift;for(int j=0;j<6;++j)if(g>>j&1)x^=basis[j];
                    if(!(diff[x]>>e&1))throw std::logic_error("missing loop");
                    for(int v:basis){
                        if(!(diff[x]>>(e^v)&1))throw std::logic_error("missing cube edge");
                        if((std::popcount(unsigned(g))&1) && !(diff[x]>>(e^v^first)&1))
                            throw std::logic_error("missing even-distance edge");
                    }
                }
                return true;
            }
        }
    }
    return false;
}
int main(){
    int copies=0,fibs=0,joint=0,constant_lane=0,exceptions=0;std::array<std::array<bool,4096>,7> covered{};
    for(int s=0;s<64;++s)for(int t=0;t<64;++t){
        Rows diff{};
        for(int x=0;x<64;++x)for(int y=0;y<64;++y)
            for(int i:{0,1})for(int j:{0,1}){
                int u=x^y,v=((x+s+i)^(y+t+j))&63;
                diff[u]|=one<<(u^v);
            }
        Word common=~Word(0);for(Word row:diff)common&=row;
        bool six=embedded(diff,common),fib=false;
        for(int e:symbols(common)){
            bool includes=true;
            for(int m=0;m<64;++m)if(!(m&(m>>1)) && !(common>>(e^m)&1)){includes=false;break;}
            fib|=includes;
        }
        copies+=six;fibs+=fib;joint+=six&&fib;
        bool one_constant=(s&31)==0||(s&31)==31||(t&31)==0||(t&31)==31;
        constant_lane+=one_constant;exceptions+=six!=one_constant;
        if(six||fib)for(int L=1;L<=6;++L)for(int h=0;h<=6-L;++h){
            int mask=(1<<L)-1;
            covered[L][(((s>>h)&mask)<<L)|((t>>h)&mask)]=true;
        }
    }
    if(exceptions||copies!=496||fibs!=32||joint!=32)throw std::logic_error("six-bit census mismatch");
    std::cout<<"six-bit relabelings "<<copies<<", coordinate Fibonacci translates "<<fibs<<", intersection "<<joint<<'\n';
    std::cout<<"one lane constant on its first five sites "<<constant_lane<<", membership disagreements "<<exceptions<<'\n';
    for(int L=1;L<=6;++L){
        int count=0;for(bool v:covered[L])count+=v;
        std::cout<<"width "<<L<<", proved by projecting these laws "<<count<<" / "<<(1<<(2*L))<<'\n';
    }
}
