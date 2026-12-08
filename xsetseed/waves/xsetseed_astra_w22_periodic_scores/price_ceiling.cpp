// Dual of interval scheduling: charge each covered position its largest enclosing price density.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <queue>
#include <string>
#include <vector>
using U=std::uint64_t;
using Wide=__uint128_t;
struct Node { std::array<int,4> next{}; int fail=0; std::array<int,17> density{}; };
std::string decimal(Wide x) {
    std::string s;
    do {s.push_back('0'+int(x%10));x/=10;}while(x);
    std::reverse(s.begin(),s.end());return s;
}
int main(int argc,char** argv) {
    // Density units are 1/ticks of a microbit. Inputs are upward-rounded per class if requested.
    const int ticks=argc>1?std::stoi(argv[1]):256;
    std::vector<Node> trie(1);std::vector<int> values;int L,s,t,v,cut,width=0;
    while(std::cin>>L>>s>>t>>v>>cut){
        if(L<1||L>16||v<0)return 2;
        width=std::max(width,L);int id=0;
        for(int j=0;j<L;j++){
            int c=((s>>j)&1)+2*((t>>j)&1);
            if(!trie[id].next[c]){trie[id].next[c]=trie.size();trie.emplace_back();}
            id=trie[id].next[c];
        }
        int price=(int64_t(v)*ticks+L-1)/L;
        trie[id].density[L]=std::max(trie[id].density[L],price);values.push_back(price);
    }
    if(!width)return 2;
    std::queue<int> pending;for(int id:trie[0].next)if(id)pending.push(id);
    while(!pending.empty()){
        int id=pending.front();pending.pop();int f=trie[id].fail;
        for(int j=1;j<=width;j++)trie[id].density[j]=std::max(trie[id].density[j],trie[f].density[j]);
        for(int ch=0;ch<4;ch++){int v=trie[id].next[ch];if(v){trie[v].fail=trie[f].next[ch];pending.push(v);}
            else trie[id].next[ch]=trie[f].next[ch];}
    }
    // At offset r after the central site only terminal lengths at least r+1 contain it.
    for(auto& node:trie)for(int j=width-1;j;j--)node.density[j]=std::max(node.density[j],node.density[j+1]);
    int count=trie.size();std::sort(values.begin(),values.end());values.erase(std::unique(values.begin(),values.end()),values.end());
    std::vector<U> start(count),a(count),b(count);start[0]=1;
    auto step=[&](const std::vector<U>& from,std::vector<U>& dest){
        std::fill(dest.begin(),dest.end(),0);
        for(int i=0;i<count;i++)if(from[i])for(int j:trie[i].next)dest[j]+=from[i];
    };
    for(int i=0;i<width-1;i++){step(start,b);start.swap(b);}
    U total=U(1)<<(4*width-2);Wide sum=0;int last=0;
    for(int price:values){
        a=start;
        for(int i=1;i<=width;i++){
            step(a,b);for(int k=0;k<count;k++)if(trie[k].density[i]>=price)b[k]=0;a.swap(b);
        }
        U nohit=0;for(U x:a)nohit+=x;
        sum+=Wide(total-nohit)*(price-last);last=price;
    }
    std::cout<<width<<','<<ticks<<','<<total<<','<<decimal(sum)<<','<<values.size()<<'\n';
}
