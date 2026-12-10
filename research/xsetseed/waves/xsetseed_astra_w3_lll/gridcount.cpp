#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <gmpxx.h>
using U=unsigned long;
using W=unsigned __int128;
struct Piece{U value,length;long slope;};
Piece piece(U x,U q,U h,U m){
    U t=(W(q)*x)&(m-1),val,end;long slope=0;
    if(t<h){end=h;val=h;}
    else if(t<2*h){end=2*h;val=2*h-t;slope=-long(q);}
    else if(t<m-2*h){end=m-2*h;val=0;}
    else if(t<m-h){end=m-h;val=t-(m-2*h);slope=q;}
    else{end=m;val=h;}
    return {val,q?1+(end-t-1)/q:m-x,slope};
}
int main(int argc,char**){
    int n,k;std::array<U,3> q,r;
    while(std::cin>>n>>k>>q[0]>>r[0]>>q[1]>>r[1]>>q[2]>>r[2]){
        if(argc==1&&(n!=64||k<4||k>10))continue;
        U m=1ul<<(n-k),probes=1;std::array<U,3> h;mpz_class denom(m),sum(0);
        for(int i=0;i<3;++i){h[i]=std::bit_ceil(std::max(1ul,r[i]));U b=m/h[i];probes*=std::min(3ul,b);
            if(b<=2)h[i]=0;else denom*=h[i];}
        for(U x=0;x<m;){
            U l=m-x;std::array<Piece,3> p;
            for(int i=0;i<3;++i){p[i]=h[i]?piece(x,q[i],h[i],m):Piece{1,m-x,0};l=std::min(l,p[i].length);}
            if(std::none_of(p.begin(),p.end(),[](Piece a){return !a.slope&&!a.value;})){
                // Newton forward differences of a cubic. Sum binom(j,t) = binom(l,t+1).
                mpz_class v[4];
                for(long j=0;j<4;++j){v[j]=1;for(auto a:p)v[j]*=mpz_class(a.value)+j*a.slope;}
                mpz_class comb=l;
                for(int j=0;j<4&&U(j)<l;++j){
                    sum+=comb*v[0];
                    for(int z=0;z<3-j;++z)v[z]=v[z+1]-v[z];
                    comb*=l-j-1;comb/=j+2;
                }
            }
            x+=l;
        }
        mpq_class prob(sum,denom);prob.canonicalize();
        std::cout<<k<<' '<<probes<<' '<<prob.get_num()<<' '<<prob.get_den()<<'\n';
    }
}

