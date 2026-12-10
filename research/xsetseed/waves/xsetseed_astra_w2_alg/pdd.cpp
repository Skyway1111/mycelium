// Positive Davio DAG for the Boolean quotient. Node (i,l,h) denotes l + X_i h.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>
using U=uint64_t;using Id=uint32_t;using W=std::vector<Id>;
struct Node {int i;Id l,h;bool operator==(const Node&)const=default;};
struct Hash {size_t operator()(Node n) const {U p=U(n.l)*0x9e3779b185ebca87ULL^U(n.h)*0xc2b2ae3d27d4eb4fULL^n.i;return p^(p>>32);}};
struct PDD {
 std::vector<Node> ns{{100,0,0},{100,0,0}};
 std::unordered_map<Node,Id,Hash> uniq;
 std::unordered_map<U,Id> plus,times;
 U requests=0,misses=0,terms=0,emits=0;
 Id node(int i,Id a,Id b){if(!b)return a;auto [it,newkey]=uniq.try_emplace({i,a,b},ns.size());if(newkey)ns.push_back({i,a,b});return it->second;}
 Id op(bool prod,Id a,Id b){
   ++requests;if(a>b)std::swap(a,b);
   if(prod){if(a==0)return 0;if(a==1||a==b)return b;}else{if(a==0)return b;if(a==b)return 0;}
   U key=U(a)<<32|b;auto &cache=prod?times:plus;
   if(auto it=cache.find(key);it!=cache.end())return it->second;
   if(++misses>4000000)throw std::runtime_error("cache cap");
   auto A=ns[a],B=ns[b];int i=std::min(A.i,B.i);
   if(A.i!=i)A={i,a,0};
   if(B.i!=i)B={i,b,0};
   Id low=op(prod,A.l,B.l),hi;
   if(prod){
     if(!A.h)hi=op(true,A.l,B.h);
     else if(!B.h)hi=op(true,A.h,B.l);
     else {
       Id x=op(false,A.l,A.h),y=op(false,B.l,B.h);
       hi=op(false,low,op(true,x,y));
     }
   }else hi=op(false,A.h,B.h);
   Id ret=node(i,low,hi);cache.emplace(key,ret);return ret;
 }
 void monomials(Id v,U m,std::vector<U>&out){if(v==0)return;if(v==1){out.push_back(m);++terms;return;}auto n=ns[v];monomials(n.l,m,out);monomials(n.h,m|(U(1)<<n.i),out);}
 void solutions(Id v,int i,int f,U m,std::vector<U>&out){
   if(!v)return;
   if(i==f){if(v!=1)throw std::logic_error("nonterminal");out.push_back(m);++emits;return;}
   auto n=ns[v];
   if(n.i==i){solutions(n.l,i+1,f,m,out);solutions(op(false,n.l,n.h),i+1,f,m|(U(1)<<i),out);}
   else {solutions(v,i+1,f,m,out);solutions(v,i+1,f,m|(U(1)<<i),out);}
 }
};
int main(){
 int n,f,g,num,mode;
 if(!(std::cin>>n>>f>>g>>num>>mode))return 1;
 PDD D;W wire{1};for(int i=0;i<f;i++)wire.push_back(D.node(i,0,1));
 auto affine=[&](){int k,j;std::cin>>k;Id v=0;while(k--){std::cin>>j;v=D.op(false,v,wire.at(j));}return v;};
 try{
   for(int j=0;j<g;j++){Id a=affine(),b=affine();wire.push_back(D.op(true,a,b));}
   W eq;for(int j=0;j<num;j++)eq.push_back(affine());
   if(mode){for(Id e:eq){std::vector<U> tt;D.monomials(e,0,tt);std::cout<<tt.size();for(U m:tt)std::cout<<' '<<m;std::cout<<'\n';}}
   Id indicator=1;
   for(Id e:eq){indicator=D.op(true,indicator,D.op(false,1,e));if(!indicator)break;}
   std::vector<U> out;D.solutions(indicator,0,f,0,out);
   std::cout<<"ok "<<D.requests<<' '<<D.misses<<' '<<D.ns.size()<<' '<<D.terms<<' '<<out.size();
   for(U u:out)std::cout<<' '<<u;
   std::cout<<'\n';
 }catch(const std::runtime_error&e){std::cout<<"cap "<<D.requests<<' '<<D.misses<<' '<<D.ns.size()<<'\n';}
}
