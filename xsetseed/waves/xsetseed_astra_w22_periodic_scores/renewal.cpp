// Max-weight interval DP as a finite automaton on viable unfinished occurrences.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>
struct Node {std::array<int,4> to{};int price=0, future=0, cut=0;};
using State=std::vector<std::pair<int,int>>;
struct Step {int dest=0,reward=0,cut=0;};
int main(int argc,char**argv){
 int horizon=argc>1?std::stoi(argv[1]):4096;size_t limit=argc>2?std::stoul(argv[2]):60000;int tick=argc>3?std::stoi(argv[3]):1000;std::vector<Node> trie(1);unsigned length,s,t;int price,cut;
 while(std::cin>>length>>s>>t>>price>>cut){price=price/tick*tick;if(!price)continue;int u=0;for(unsigned j=0;j<length;++j){trie[u].future=std::max(trie[u].future,price);auto ch=((s>>j)&1)+2*((t>>j)&1);int v=trie[u].to[ch];if(!v){v=trie[u].to[ch]=trie.size();trie.emplace_back();}u=v;}if(price>trie[u].price){trie[u].price=price;trie[u].cut=cut;}}
 // Merge identical suffix subtries before constructing states. This also folds
 // the many free final digits of the physical symmetry classes.
 std::map<std::array<int,6>,int> types;std::vector<Node> dag(1);std::vector<int> ids(trie.size());
 for(int i=int(trie.size())-1;i>=0;--i){std::array<int,6> k{};for(int c=0;c<4;++c)k[c]=ids[trie[i].to[c]];k[4]=trie[i].price;k[5]=trie[i].cut;auto [it,added]=types.emplace(k,dag.size());if(added){Node v=trie[i];std::copy_n(k.begin(),4,v.to.begin());dag.push_back(v);}ids[i]=it->second;}
 const int root=ids[0];std::map<State,int> index;std::vector<State> states(1);index[{}]=0;std::vector<std::array<Step,4>> edges;
 for(size_t id=0;id<states.size();++id){std::array<Step,4> next{};for(int c=0;c<4;++c){State proposed;int delta=0,charge=0;
   auto push=[&](int from,int gap){int v=dag[from].to[c];if(!v)return;int d=dag[v].price-gap;if(d>delta||(d==delta&&dag[v].cut<charge)){delta=d;charge=dag[v].cut;}if(dag[v].future>gap)proposed.emplace_back(v,gap);};
   push(root,0);for(auto [v,gap]:states[id])push(v,gap);
   std::sort(proposed.begin(),proposed.end());State to;for(auto [v,gap]:proposed){if(!to.empty()&&to.back().first==v)continue;gap+=delta;if(gap<dag[v].future)to.emplace_back(v,gap);}
   auto it=index.find(to);int target=0;if(it!=index.end())target=it->second;else if(states.size()<limit){target=states.size();index.emplace(to,target);states.push_back(std::move(to));}else {
     // Retain any affordable unfinished intervals already represented by a state.
     while(!to.empty()){
       auto drop=std::min_element(to.begin(),to.end(),[&](auto a,auto b){
         return dag[a.first].future-a.second < dag[b.first].future-b.second;
       });
       to.erase(drop);auto known=index.find(to);
       if(known!=index.end()){target=known->second;break;}
     }
   }next[c]={target,delta,charge};}
   edges.push_back(next);if(states.size()>2500000)throw std::runtime_error("state limit");}
 const int64_t ticks=1LL<<24;std::vector<int64_t> V(edges.size()),W=V,C=V,D=V;
 // Directed rounding at each Bellman step. The minimum and maximum increments
 // bound the stationary rate from every initial state by additive monotonicity.
 for(int h=1;h<=horizon;++h){int64_t lo=INT64_MAX,hi=0;for(size_t i=0;i<edges.size();++i){int64_t v=0,c=0;for(auto [j,p,cut]:edges[i]){v+=V[j]+p*ticks;c+=C[j]+cut*ticks;}W[i]=v/4;D[i]=(c+3)/4;lo=std::min(lo,W[i]-V[i]);hi=std::max(hi,W[i]+1-V[i]);}V.swap(W);C.swap(D);
  if(h==1||h==16||h==64||h==256||h==horizon){std::cout<<trie.size()<<','<<dag.size()<<','<<edges.size()<<','<<h<<','<<ticks<<','<<V[0]<<','<<lo<<','<<hi<<','<<C[0]<<'\n';}
  }
}
