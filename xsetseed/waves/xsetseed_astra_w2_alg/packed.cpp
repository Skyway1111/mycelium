// Coefficients in the squarefree monomial basis of F2[X]/(X_i^2-X_i).
#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <vector>
using U=uint64_t; using P=std::vector<U>;
static U requests=0,words=0,base_calls=0,terms=0;
unsigned char small[16][16];
U mul_small(U x,U y,int level){
 ++base_calls;
 if(!x||!y)return 0;
 if(x==1||x==y)return y;
 if(y==1)return x;
 if(level==2)return small[x][y];
 int w=1<<(level-1);U mask=(U(1)<<w)-1;
 U a=x&mask,b=x>>w,c=y&mask,d=y>>w,l=mul_small(a,c,level-1);
 return l|((l^mul_small(a^b,c^d,level-1))<<w);
}
void mul(const U*x,const U*y,U*r,int k,U*scratch){
 ++requests;
 if(k==0){*r=mul_small(*x,*y,6);return;}
 int half=1<<(k-1);U *a=scratch,*b=a+half,*next=b+half;
 for(int i=0;i<half;i++){a[i]=x[i]^x[half+i];b[i]=y[i]^y[half+i];}
 mul(x,y,r,k-1,next);mul(a,b,r+half,k-1,next);
 for(int i=0;i<half;i++)r[half+i]^=r[i];
 words+=3*half;
}
int main(){
 for(int x=0;x<16;x++)for(int y=0;y<16;y++)
  for(int a=0;a<4;a++)if((x>>a)&1)for(int b=0;b<4;b++)if((y>>b)&1)small[x][y]^=1u<<(a|b);
 int n,f,g,num,mode;if(!(std::cin>>n>>f>>g>>num>>mode))return 1;
 std::vector<U> columns(1<<f);
 int k=std::max(f-6,0),sz=1<<k;P tmp(2*sz+8);std::vector<P> wire(f+1,P(sz));wire[0][0]=1;
 for(int i=0;i<f;i++){int b=1<<i;wire[i+1][b/64]|=U(1)<<(b%64);}
 auto read=[&](){int count,j;std::cin>>count;P v(sz);
  while(count--){std::cin>>j;for(int i=0;i<sz;i++)v[i]^=wire.at(j)[i];words+=sz;}return v;};
 for(int j=0;j<g;j++){P a=read(),b=read(),p(sz);mul(a.data(),b.data(),p.data(),k,tmp.data());wire.push_back(std::move(p));}
 P ind(sz);ind[0]=1;
 for(int j=0;j<num;j++){
  P p=read();
  if(j<64){
   for(int i=0;i<sz;i++)for(U bits=p[i];bits;bits&=bits-1)columns[i*64+std::countr_zero(bits)]|=U(1)<<j;
  }else if(std::any_of(p.begin(),p.end(),[](U x){return x!=0;})){
   std::cerr<<"Degree diagnostic supports 64 nonredundant leading equations.\n";return 2;
  }
  if(mode){std::vector<int> list;for(int i=0;i<sz;i++)for(U s=p[i];s;s&=s-1)list.push_back(i*64+std::countr_zero(s));
   terms+=list.size();std::cout<<list.size();for(int v:list)std::cout<<' '<<v;std::cout<<'\n';}
  p[0]^=1;P q(sz);mul(ind.data(),p.data(),q.data(),k,tmp.data());ind=std::move(q);
 }
 // Only the final indicator is converted to its values, and only if nonzero.
 std::vector<int> answers;
 if(std::any_of(ind.begin(),ind.end(),[](U x){return x!=0;})){
  for(int j=0;j<f;j++){
   if(j<6){
    U mask=0;for(int bit=0;bit<64;bit++)if(!(bit&(1<<j)))mask|=U(1)<<bit;
    for(U& x:ind)x^=(x&mask)<<(1<<j);
   }else for(int i=0;i<sz;i++)if(i&(1<<(j-6)))ind[i]^=ind[i^(1<<(j-6))];
  }
  for(int i=0;i<sz;i++)for(U x=ind[i];x;x&=x-1)answers.push_back(i*64+std::countr_zero(x));
 }
 U piv[64]={};int rank=0;std::vector<int> dims(f+1);
 for(int degree=f;degree>=0;--degree){
  dims[degree]=num-rank;
  for(int m=0;m<(1<<f)&&rank<num;++m)if(std::popcount(unsigned(m))==degree){
   U col=columns[m];while(col){int j=std::bit_width(col)-1;if(!piv[j]){piv[j]=col;++rank;break;}col^=piv[j];}
  }
 }
 std::cout<<"dims";for(int v:dims)std::cout<<' '<<v;std::cout<<'\n';
 std::cout<<"ok "<<requests<<' '<<base_calls<<' '<<words<<' '<<terms<<' '<<answers.size();
 for(int u:answers)std::cout<<' '<<u;
 std::cout<<'\n';
}
