// Exact target mean for the three cleared-anchor projections.
#include "../xsetseed_astra_w2_invgraph/common.hpp"
#include <bit>
#include <iostream>
#include <string>
using S=__int128;
using W=unsigned __int128;
std::string dec(W a){std::string s;do{s.push_back('0'+a%10);a/=10;}while(a);return {s.rbegin(),s.rend()};}
struct Interval {
    U m,q,r,i=0,lo=0,hi=0;
    bool next(){
        if(q==0||r>=m/2){if(i++)return false;lo=0;hi=m-1;return true;}
        while(i<=q){
            S c=S(i++)*m;
            lo=U(std::max<S>(0,(c-r+q-1)/S(q)));
            hi=U(std::min<S>(m-1,(c+r)/q));if(lo<=hi)return true;
        }return false;
    }
};
struct Weights {
    U m,radix,M,A,B,period,step;
    std::vector<U> prefix;
    struct Low {U t,off,w;};std::vector<Low> lows;
    Weights(int n,int k,int b):m(1ull<<(n-k)),radix(1ull<<(n-2*b)),M(1ull<<b),
        A(radix>>k),B(M>>k),period(B*B),step(std::min(64ull,M)),prefix(1+M/step){
        if(!A||!B)throw std::runtime_error("requires two nonempty untruncated windows");
        U sum=0;for(U i=0;i<M;++i){
            if(!(i&(step-1)))prefix[i/step]=sum;sum+=weight((K1*i)&(M-1));
        }prefix.back()=sum;if(sum!=period)throw std::runtime_error("triangle area discrepancy");
        for(long long a=1-static_cast<long long>(A);a<static_cast<long long>(A);++a){
            U t=(I1*U(a)-G)&(radix-1);
            U v=((K1*(t+G)-U(a))/radix)&(M-1);
            lows.push_back({t,(I1*v)&(M-1),A-U(std::abs(a))});
        }
    }
    U weight(U z)const{U dist=std::min(z,(-z)&(M-1));return B>dist?B-dist:0;}
    U partial(U p)const{
        U i=p&-step,sum=prefix[i/step],v=K1*i;
        for(;i<p;++i,v+=K1)sum+=weight(v&(M-1));
        return sum;
    }
    W integral(U p)const{return W(p/M)*period+partial(p&(M-1));}
    W interval(U lo,U hi)const{
        W total=0;
        for(auto [t,off,w]:lows){
            if(hi<t)continue;
            U l=(lo>t?(lo-t+radix-1)/radix:0),h=(hi-t)/radix;
            if(l<=h)total+=w*(integral(off+h+1)-integral(off+l));
        }return total;
    }
};
int main(){
    int n,k;std::array<U,3> q,r;
    while(std::cin>>n>>k>>q[0]>>r[0]>>q[1]>>r[1]>>q[2]>>r[2]){
        int b=(27*n+32)/64;if(k>n-2*b||n==64&&(k<4||k>10))continue;
        U m=1ull<<(n-k);Weights w(n,k,b);std::array<Interval,3> it;
        for(int j=0;j<3;++j){it[j]={m,q[j],r[j]};it[j].next();}
        W total=0;U spans=0;
        for(;;){
            U lo=std::max({it[0].lo,it[1].lo,it[2].lo}),hi=std::min({it[0].hi,it[1].hi,it[2].hi});
            if(lo<=hi){total+=w.interval(lo,hi);++spans;}
            int j=it[0].hi==hi?0:it[1].hi==hi?1:2;if(!it[j].next())break;
        }
        W denom=W(w.A)*w.A*w.B*w.B*w.B;
        if(w.interval(0,m-1)!=denom||total>denom)throw std::runtime_error("mass mismatch");
        std::cout<<n<<' '<<k<<' '<<dec(total)<<' '<<dec(denom)<<' '<<spans<<std::endl;
    }
}

