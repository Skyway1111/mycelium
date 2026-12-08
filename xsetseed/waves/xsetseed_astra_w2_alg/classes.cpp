// Count prefix classes by their size without enumerating the fixed seed bits.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>
using U=uint64_t; using Wide=__uint128_t;
U mask(int n){return n==64?~U(0):(U(1)<<n)-1;}
std::string dec(Wide x){if(x<10)return std::string(1,'0'+x);return dec(x/10)+char('0'+x%10);}
struct Type{U base,mass;};
int main(int argc,char**argv){
 int n=std::stoi(argv[1]),f=std::stoi(argv[2]);U G=0x9e3779b97f4a7c15ULL&mask(n);if(argc>3)G=(-G)&mask(n);
 int a=(30*n+32)/64; unsigned h=1u<<f;
 std::vector<U> del(h),hist(h+1);U all=0;
 for(unsigned z=0;z<h;z++){U d=U(z)<<(n-f);for(int k=a;k<n;k*=2)d^=d>>k;del[z]=d;all|=d;}
 std::vector<int> band;
 std::vector<std::vector<Type>> gaps;
 for(int i=0;i<n-f;){
  if((all>>i)&1){band.push_back(i++);continue;}
  int lo=i;while(i<n-f&&!((all>>i)&1))++i;
  int len=i-lo;U L=U(1)<<len,g=(G>>lo)&(L-1);std::vector<Type> types;
  for(int t=0;t<len;t++){
   U d=U(1)<<(t+1),r=(d>>1)-1;
   for(int c=0;c<2;c++){
    U left=c?g:0,right=c?L:g,first=left+((r-left)&(d-1));
    if(first<right)types.push_back({((first-g)&(L-1))<<lo,1+(right-1-first)/d});
   }
  }
  types.push_back({((L-1-g)&(L-1))<<lo,1});
  if(std::accumulate(types.begin(),types.end(),U(0),[](U s,Type t){return s+t.mass;})!=L)return 2;
  gaps.push_back(types);
 }
 std::vector<Wide> H(h+1);U reps=0;std::vector<U> keys(h);
 auto classify=[&](U base,Wide count){
  for(unsigned z=0;z<h;z++){U t=((base^del[z])+G)&mask(n);keys[z]=(t^(t>>a))&mask(n-f);}
  std::sort(keys.begin(),keys.end());
  for(unsigned j=0,i;j<h;j=i){for(i=j+1;i<h&&keys[i]==keys[j];++i){}H[i-j]+=count;}
  ++reps;
 };
 auto recurse=[&](auto&&self,int d,U b,Wide c)->void{
  if(d==(int)gaps.size()){classify(b,c);return;}
  for(auto t:gaps[d])self(self,d+1,b|t.base,c*t.mass);
 };
 for(U v=0;v<(U(1)<<band.size());v++){
  U base=0;for(unsigned j=0;j<band.size();j++)base|=((v>>j)&1)<<band[j];
  recurse(recurse,0,base,1);
 }
 Wide tot=0,classes=0;for(unsigned i=1;i<=h;i++){tot+=i*H[i];classes+=H[i];}
 if(tot!=(Wide(1)<<n))return 3;
 std::cout<<"{\"n\":"<<n<<",\"f\":"<<f<<",\"G\":"<<G<<",\"type_combinations\":"<<reps<<",\"total_classes\":"<<dec(classes)<<",\"histogram\":[";
 for(unsigned i=0;i<=h;i++)std::cout<<(i?",":"")<<dec(H[i]);
 std::cout<<"]}\n";
}
