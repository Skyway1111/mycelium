#include <array>
#include <vector>
#include <cstdio>
#include <queue>
#include <algorithm>
#include <cstdlib>
#include <random>
struct Node{std::array<int,4> next{};int fail=0;std::vector<std::pair<int,int>> offer;};
int main(int argc,char**argv){int L,a,b,g,c;std::vector<Node> nodes(1);while(std::scanf("%d%d%d%d%d",&L,&a,&b,&g,&c)==5){int v=0;for(int i=0;i<L;i++){int key=(a>>i&1)+2*(b>>i&1),q=nodes[v].next[key];if(!q){q=nodes.size();nodes[v].next[key]=q;nodes.emplace_back();}v=q;}nodes[v].offer.emplace_back(L,g);}
 std::queue<int> que;for(int q:nodes[0].next)if(q)que.push(q);
 while(!que.empty()){int u=que.front();que.pop();int f=nodes[u].fail;for(auto z:nodes[f].offer)nodes[u].offer.push_back(z);for(int j=0;j<4;j++){int v=nodes[u].next[j];if(v){nodes[v].fail=nodes[f].next[j];que.push(v);}else nodes[u].next[j]=nodes[f].next[j];}}
 int count=argc>1?std::atoi(argv[1]):30000000;std::mt19937_64 rng(230718);unsigned long long val[32]{},word=0;int state=0;
 for(int i=1;i<=count;i++){if((i-1)%32==0)word=rng();state=nodes[state].next[word&3];word>>=2;auto v=val[(i-1)&31];for(auto [l,price]:nodes[state].offer)v=std::max(v,val[(i-l)&31]+price);val[i&31]=v;}
 std::printf("%d,%llu,%.12f\n",count,val[count&31],2.48*val[count&31]/count/1e6);}
