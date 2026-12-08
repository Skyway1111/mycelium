// Packed Gaussian elimination and constant-work Gray traversal of any full-rank fiber.
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>
using U=uint64_t;
constexpr U K=0xbf58476d1ce4e5b9ULL,J=0x94d049bb133111ebULL,G=0x9e3779b97f4a7c15ULL;
struct Row{U s=0,l=0,h=0;void add(const Row&r){s^=r.s;l^=r.l;h^=r.h;}};
U inv(U a){U x=1;for(int i=0;i<6;++i)x*=2-a*x;return x;}
int main(int argc,char**argv){
 if(argc!=6)return 2;int n=atoi(argv[1]),bits=atoi(argv[5]);if(n<12||n>64||bits<0||bits>n)return 2;
 U m=n==64?~U(0):(U(1)<<n)-1;int a=(30*n+32)/64,b=(27*n+32)/64;
 std::ifstream in(argv[2]);std::array<Row,64> B{};std::vector<Row> null;
 auto reduce=[&](Row &v){while(v.s){auto &p=B[std::countr_zero(v.s)];if(!p.s)break;v.add(p);}};
 for(int i=0;i<n;++i){U l,r;if(!(in>>std::hex>>l>>r))return 2;U bit=U(1)<<i;
    for(Row v: {Row{l&m,bit,0},Row{r&m,0,bit}}){reduce(v);if(v.s)B[std::countr_zero(v.s)]=v;else null.push_back(v);}}
 Row org{strtoull(argv[3],nullptr,16)&m,0,0};reduce(org);if(org.s||null.size()!=size_t(n))return 2;
 U j=strtoull(argv[4],nullptr,16),gray=j^(j>>1),steps=bits==64?0:(U(1)<<bits),end=j+steps;
 if((j&~m)||(bits==64&&j!=0)||(bits<n && j>m-(steps-1)))return 2;
 while(gray){org.add(null[std::countr_zero(gray)]);gray&=gray-1;}
 U x=org.l,y=org.h,ki=inv(K),ji=inv(J);
 do{
    U v=x*ji&m;v^=v>>b;v^=v>>(2*b);v=v*ki&m;v^=v>>a;v^=v>>(2*a);
    U z=(v+G)&m;z=(z^(z>>a))*K&m;z=(z^(z>>b))*J&m;
    if(z==y)std::cout<<std::hex<<v<<"\n";
    ++j;if(j==end)break;auto &p=null[std::countr_zero(j)];x^=p.l;y^=p.h;
 }while(true);
}
