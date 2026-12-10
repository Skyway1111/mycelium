// Independent direct affine-graph scan. Widths <=28 cover all points; 64 uses shards.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>
using U=uint64_t;
constexpr U G=0x9e3779b97f4a7c15ULL,K=0xbf58476d1ce4e5b9ULL,J=0x94d049bb133111ebULL;
U inv(U a){U v=1;for(int i=0;i<6;++i)v*=2-a*v;return v;}
U rev(U x,int s){U v=x;for(int i=s;i<64;i*=2)v^=v>>i;return v;}
int main(int argc,char**argv){
 if(argc<2)return 2;int n=atoi(argv[1]),a=(30*n+32)/64,b=(27*n+32)/64;
 U m=n==64?~U(0):(U(1)<<n)-1, W=2*((U(1)<<(n-a))-1),ik=inv(K),ij=inv(J);
 auto v=[&](U x){return ik*rev((ij*x)&m,b)&m;};
 auto pass=[&](U l,U r){return ((r-l-G+W)&m)<=2*W;};
 U size=n==64?(1ULL<<22):1ULL<<n,start=argc>=4?strtoull(argv[3],nullptr,0):0;
 std::vector<U> ts;
 if(argc>=3)ts={strtoull(argv[2],nullptr,0)&m};
 else{
   std::vector<std::pair<int,U>> scores;U seed=0x93bc82f7d47197d7ULL;
   std::vector<U> xs(1024);for(auto &x:xs){seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;x=seed&m;}
   for(int i=0;i<n;++i)for(int j=i;j<n;++j){
     U tau=(U(1)<<i)|(U(1)<<j);int cnt=0;for(U x:xs)cnt+=pass(v(x),v(x^tau));
     scores.emplace_back(cnt,tau);}
   std::sort(scores.rbegin(),scores.rend());for(auto s:scores)ts.push_back(s.second);
 }
 for(U tau:ts){
   U L=0,Z=0,P=0,Q=0;int k=5;U sm=(U(1)<<(64-k))-1;
   U clear=(~U(0)<<59)|(((U(1)<<5)-1)<<32)|(((U(1)<<5)-1)<<5);
   U radius=0;
   if(n==64){U sum=0;for(int s:{32,5}){U r=(15289ULL*ik*(U(1)<<s))&sm;sum+=std::min(r,(-r)&sm);}
      radius=15289*((U(1)<<35)-2)+31*sum;}
   for(U i=0;i<size;++i){
     U x=(start+i*(argc>=5?G:1))&m,l=v(x),r=v(x^tau);L+=pass(l,r);Z+=((rev(r,a)-rev(l,a)-G)&m)==0;
     if(n==64){U yl=rev(ij*x,b)&~clear,yr=rev(ij*(x^tau),b)&~clear;
       U scaled=15289*(ik*(yr-yl)-G)&sm;P+=std::min(scaled,(-scaled)&sm)<=radius;
       Q+=(r-l)==0x9e3779b8af1b4e65ULL;}
   }
   if(Z==0||argc>=3){
    std::cout<<"{\"n\":"<<n<<",\"tau\":"<<tau<<",\"start\":"<<start<<",\"points\":"<<size
       <<",\"L\":"<<L<<",\"Z\":"<<Z<<",\"projected\":"<<P<<",\"witness_D\":"<<Q<<"}\n";break;}
 }
}
