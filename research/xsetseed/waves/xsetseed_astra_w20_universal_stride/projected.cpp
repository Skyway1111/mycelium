// Exact star covers after grouping rows by all but their k bottom bits.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>
using V=std::array<std::uint64_t,16>;
using U=std::uint64_t;
using B=unsigned __int128;
using T=std::array<std::array<std::array<unsigned,4>,16>,4>;
T tr{};
int maximum;
int allowed[17][4]{};
void visit(int l,unsigned s,unsigned t,int skip,const V& v){
    U edges=0;for(int j=1;j<16;++j)edges+=v[j];
    if(l>=6 && edges<(U(allowed[l][skip])+1))std::cout<<l<<' '<<s<<' '<<t<<' '<<skip<<' '<<edges<<'\n';
    if(l==maximum)return;
    if(l>=skip && edges*(U(1)<<(maximum-l))>U(allowed[maximum][skip]))return;
    for(unsigned g=0;g<4;++g){
        V n{};for(int j=1;j<16;++j)if(v[j]){
            auto& a=tr[g][j];
            if(l<skip){n[a[0]|a[2]]+=v[j];n[a[1]|a[3]]+=v[j];}
            else for(auto dest:a)n[dest]+=v[j];
        }
        visit(l+1,s|((g&1)<<l),t|((g>>1)<<l),skip,n);
    }
}
int main(int argc,char** argv){
    maximum=argc>1?std::atoi(argv[1]):16;if(maximum<6||maximum>16)return 1;
    for(int l=3;l<=maximum;++l)for(int k=0;k<=3;++k){
        U low=0,high=U(1)<<((7*l-2*k+4)/5);
        while(low+1<high){U mid=(low+high)/2;B e=mid;if(e*e*e*e*e<(B(1)<<(7*l-2*k)))low=mid;else high=mid;}
        allowed[l][k]=low;
    }
    for(unsigned g=0;g<4;++g)for(unsigned st=1;st<16;++st)for(unsigned c=0;c<4;++c)if(st>>c&1)for(int x:{0,1})for(int y:{0,1}){
        int a=x+(g&1)+(c&1),b=y+(g>>1)+(c>>1);tr[g][st][2*(x^y)+((a^b)&1)]|=1u<<((a>>1)|((b>>1)<<1));
    }
    V start{};start[15]=1;for(int k=0;k<=3;++k)visit(0,0,0,k,start);
}
