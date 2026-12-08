// Independent finite-word DP for cross-checks and counter verification.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <queue>
#include <random>
#include <vector>
struct Entry { int len, price, cut; };
struct Node { std::array<int,4> next{}; int fail=0; std::vector<Entry> outputs; };
int main(int argc,char** argv) {
    int steps=argc>1?std::stoi(argv[1]):1000000;
    int tick=argc>2?std::stoi(argv[2]):1;
    std::vector<Node> trie(1);int l,x,y,p,c;
    while(std::cin>>l>>x>>y>>p>>c) {
        int u=0;
        for(int j=0;j<l;j++) {
            int ch=((x>>j)&1)+2*((y>>j)&1);
            if(!trie[u].next[ch]) {trie[u].next[ch]=trie.size();trie.emplace_back();}
            u=trie[u].next[ch];
        }
        trie[u].outputs.push_back({l,p/tick*tick,c});
    }
    std::queue<int> q;
    for(int v:trie[0].next)if(v)q.push(v);
    while(!q.empty()){
        int u=q.front();q.pop();int f=trie[u].fail;
        trie[u].outputs.insert(trie[u].outputs.end(),trie[f].outputs.begin(),trie[f].outputs.end());
        for(int ch=0;ch<4;ch++){
            int v=trie[u].next[ch];if(v){trie[v].fail=trie[f].next[ch];q.push(v);}else trie[u].next[ch]=trie[f].next[ch];
        }
    }
    std::mt19937_64 rng(222220);int u=0;std::array<int64_t,32> val{},charge{};uint64_t bits=0;
    for(int i=1;i<=steps;i++){
        if(i%32==1)bits=rng();
        u=trie[u].next[bits&3];bits>>=2;
        int k=i%32;val[k]=val[(i-1)%32];charge[k]=charge[(i-1)%32];
        for(auto a:trie[u].outputs){
            int last=(i-a.len)%32;
            if(val[last]+a.price>val[k]||(val[last]+a.price==val[k]&&charge[last]+a.cut<charge[k])){
                val[k]=val[last]+a.price;charge[k]=charge[last]+a.cut;
            }
        }
    }
    std::cout<<steps<<','<<tick<<','<<val[steps%32]<<','<<charge[steps%32]<<'\n';
}
