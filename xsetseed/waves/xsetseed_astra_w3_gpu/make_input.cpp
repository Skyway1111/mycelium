#include "matrix.hpp"
#include <fstream>
#include <string>
int main(int argc,char**argv){
 if(argc!=4)return 2;U s=std::stoull(argv[1]);int d=std::stoi(argv[2]);if(d<0||d>32)return 2;Model f(64);
 auto b=random_matrix(64,s);U u=randword(s);Pair point{f.f(u+G),f.f(u)};
 auto mix=random_matrix(64,s),lmat=random_matrix(64,s);
 std::array<Row,64> rows{};
 for(int j=0;j<64;j++){
  U l=d?lin(mix.col,lmat.col[j]&mask(64-d)):(1ull<<j);
  U h=d?lin(mix.col,b.col[j]&~mask(d)):b.col[j];
  for(int i=0;i<64;i++){rows[i].l|=((l>>i)&1)<<j;rows[i].h|=((h>>i)&1)<<j;}
 }
 std::ofstream file(argv[3]);for(auto &r:rows){r.rhs=(std::popcount(r.l&point.l)^std::popcount(r.h&point.h))&1;
  file<<std::hex<<r.l<<" "<<r.h<<" "<<r.rhs<<"\n";}
 auto graph=solve(rows);Split split(64,6,graph.axes);Basis axes=split.shared?graph.axes:split.axes;
 Pair piv[128]{};U labels[128]{};
 auto top=[](Pair v){return v.h?127-std::countl_zero(v.h):63-std::countl_zero(v.l);};
 auto reduce=[&](Pair v,U& label,bool insert){while(v.h||v.l){int i=top(v);
  if(!(piv[i].h||piv[i].l)){if(!insert)throw std::runtime_error("planting outside chart");piv[i]=v;labels[i]=label;return;}
  v=v^piv[i];label^=labels[i];}};
 for(int j=0;j<64;j++){U label=1ull<<j;reduce(axes[j],label,true);}U index=0;reduce(graph.base^point,index,false);
 printf("{\"seed\":%s,\"rank_each\":%d,\"u\":%llu,\"index\":%llu,\"file\":\"%s\"}\n",argv[1],64-d,u,index,argv[3]);
}
