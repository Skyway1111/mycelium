// Enumerate supports along hyperplane flags with exact support/word-weight bounds.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <vector>
using U=uint64_t;
struct Word{U lo,hi; auto operator<=>(const Word&)const=default;};
Word join(Word a,Word b){return {a.lo|b.lo,a.hi|b.hi};}
int wt(Word v){return std::popcount(v.lo)+std::popcount(v.hi);}
std::array<U,64> gen;
int dim(Word s){
    U piv[64]{};int rank=0;
    for(int i=0;i<64;i++)if((s.lo>>i)&1){
        U v=gen[i]&~s.hi;
        while(v){int j=63-std::countl_zero(v);if(!piv[j]){piv[j]=v;rank++;break;}v^=piv[j];}
    }
    return std::popcount(s.lo)-rank;
}
int main(int argc,char**argv){
    if(argc<4)return 2;
    std::ifstream m("matrix64.txt");for(auto& g:gen)m>>std::hex>>g;
    std::ifstream f(argv[1]);std::vector<Word> bywt[129];Word z;
    while(f>>std::hex>>z.hi>>z.lo)bywt[wt(z)].push_back(z);
    int k=std::stoi(argv[2]),s=std::stoi(argv[3]);std::vector<int> bound(k+1);bound[k]=s;
    for(int i=k;i>1;i--)bound[i-1]=(bound[i]*((1<<i)-2))/((1<<i)-1);
    // Optional tighter level bounds are for witness search.
    for(int i=1;3+i<argc;i++)bound[i]=std::min(bound[i],std::stoi(argv[3+i]));
    std::set<Word> cur;
    for(int w=1;w<=bound[1];w++)cur.insert(bywt[w].begin(),bywt[w].end());
    std::cerr<<1<<" "<<bound[1]<<" "<<cur.size()<<"\n";
    for(int j=2;j<=k;j++){
        std::set<Word> next;
        for(Word prev:cur){
            if(dim(prev)>=j)next.insert(prev);
            int lim=bound[j]-(wt(prev)+1)/2;
            for(int w=1;w<=lim;w++)for(Word v:bywt[w]){
                Word c=join(prev,v);if(c==prev||wt(c)>bound[j])continue;
                if(j==k){std::cout<<k<<" "<<wt(c)<<" "<<std::hex<<c.hi<<" "<<c.lo<<"\n";return 0;}
                next.insert(c);
            }
        }
        std::cerr<<j<<" "<<bound[j]<<" "<<next.size()<<"\n";
        cur=std::move(next);
    }
    if(!cur.empty()){Word c=*cur.begin();std::cout<<k<<" "<<wt(c)<<" "<<std::hex<<c.hi<<" "<<c.lo<<"\n";}
}
