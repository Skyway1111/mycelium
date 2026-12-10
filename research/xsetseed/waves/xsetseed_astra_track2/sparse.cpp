// Enumerate signed subsets for all round-one XOR differences through weight w.
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
using U=uint64_t;
constexpr U G=0x9E3779B97F4A7C15ULL,K=0xBF58476D1CE4E5B9ULL;
U inv=1, bound=2*((U(1)<<34)-1);int limit;
std::array<U,8> count{},words{},pass{};
void visit(int next,int weight,U beta,U sub,U delta,U D){
    count[weight]++;
    if(!sub)words[weight]++;
    if(D-G<=bound || G-D<=bound){
        pass[weight]++;
        std::cout<<"{\"weight\":"<<weight<<",\"beta\":"<<beta<<",\"sub\":"<<sub<<",\"dy\":"<<delta<<"}\n";
    }
    if(weight==limit)return;
    for(int j=next;j<64;j++){
        U b=U(1)<<j,v=inv<<j;
        visit(j+1,weight+1,beta|b,sub,delta+b,D+v);
        if(j!=63)visit(j+1,weight+1,beta|b,sub|b,delta-b,D-v);
    }
}
int main(int argc,char**argv){
    limit=std::atoi(argv[1]);for(int i=0;i<6;i++)inv*=2-K*inv;
    visit(0,0,0,0,0,0);
    for(int i=0;i<=limit;i++)std::cerr<<i<<" "<<words[i]<<" "<<count[i]<<" "<<pass[i]<<"\n";
}
