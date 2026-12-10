// Periodic source alphabets and the exact reachable carries for every right digit.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using Mask=uint64_t;
using Row=std::array<unsigned char,16>;
using Matrix=std::array<Row,16>;
int digits(std::string w,int B,int phase){int v=0;for(int j=0;j<B;++j)v|=(w[(j+phase)%w.size()]-'0')<<j;return v;}
struct Transfer{
 int n,s,t;std::vector<Row> raw;
 Transfer(int B,int first,int second):n(1<<B),s(first),t(second),raw(n*n){
  for(int x=0;x<n;++x)for(int v=0;v<n;++v)for(int k=0;k<4;++k){int a=x+s+(k&1),b=(x^v)+t+(k>>1);raw[v*n+((a^b)&(n-1))][1<<k]|=1<<((a/n)|((b/n)<<1));}
  for(auto &r:raw)for(unsigned q=1;q<16;++q)r[q]=r[q&(q-1)]|r[q&-q];
 }
 Matrix make(Mask S){Matrix out{};for(int y=0;y<n;++y){Row z{};for(Mask m=S;m;m&=m-1){const Row &a=raw[std::countr_zero(m)*n+y];for(int i=1;i<16;++i)z[i]|=a[i];}for(int k=1;k<16;++k)if(z[k])++out[k][z[k]];}return out;}
 double test(Mask S,int depth){auto M=make(S);std::array<double,16> v{};v.fill(1);v[0]=0;double unit=std::pow(double(std::popcount(S))/n,.6)*n;double r=0;
  for(int h=0;h<depth;++h){std::array<double,16>w{};for(int i=1;i<16;++i)for(int j=1;j<16;++j)w[i]+=M[i][j]*v[j]/unit;v=w;if(h+1==depth)r=std::log2(v[15])/(h+1);}
  return r;
 }
};
int main(int argc,char**argv){if(argc<5)return 2;std::string a=argv[1],b=argv[2];int B=std::stoi(argv[3]),rounds=std::stoi(argv[4]);int n=1<<B;if(B>6)return 2;int phase=argc>5?std::stoi(argv[5]):0;Transfer f(B,digits(a,B,phase),digits(b,B,phase));std::mt19937_64 rng(22);double best=100;Mask winner=0;long long tests=0;
 auto check=[&](Mask S){if(!S || std::popcount(S)==n)return 1.;auto r=f.test(S,12);++tests;if(r<best){best=r;winner=S;}return r;};
 if(B<=4){for(Mask S=1;S+1<(Mask(1)<<n);++S)check(S);}else{Mask all=n==64?~Mask(0):(Mask(1)<<n)-1;for(int attempt=0;attempt<rounds;++attempt){Mask S=Mask(1)<<(rng()%n);if(attempt%3)S|=rng()&rng()&all;if(attempt%3==2)S=all^S;double v=check(S);bool changed=true;while(changed){changed=false;int off=rng()%n;for(int i=0;i<n;++i){Mask z=S^(Mask(1)<<((off+i)%n));auto r=check(z);if(r<v-1e-10){v=r;S=z;changed=true;}}}}}
 std::cout<<a<<','<<b<<','<<B<<','<<phase<<','<<tests<<','<<winner<<','<<std::popcount(winner)<<','<<best<<','<<f.test(winner,70)<<'\n';}
