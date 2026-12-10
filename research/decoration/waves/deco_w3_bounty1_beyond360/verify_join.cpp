#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <tuple>
#include <vector>
#define main upstream_forward_main
#include "../../ref/worldtodecoration.cpp"
#undef main
using U=uint64_t;
using Ref=Xoroshiro128PlusPlus;
constexpr U mask(int n){return n==64?~U(0):(U(1)<<n)-1;}
struct Stats { U groups=0,single=0,dense=0,hits=0,tiles=0,meanScreen=0;};
struct Row {unsigned k,l;bool carry;U members;};
template<int N,int B> struct Join{
    static constexpr int R=1<<B,H=N/2;
    static constexpr int scale(int v){return (v*N+32)/64;}
    static constexpr int alpha=scale(30),beta=scale(27),c=scale(31),r=scale(17);
    static constexpr int m=alpha-B,j=2*alpha-B,h=N-j,s=j-beta;
    static constexpr U fields=(U(R-1)<<m)|(U(R-1)<<j), lanes=mask(R);
    using Planes=std::array<U,N>;
    struct Anchor{U z;unsigned sig;};
    std::vector<std::array<U,N-s>> table;
    std::map<std::tuple<int,int,int>,std::vector<Row>> charts;
    U dec;int cx,cz;Stats count;std::vector<U> hits;
    static U rotate(U x,int k){return ((x<<k)|((x&mask(N))>>(N-k)))&mask(N);}
    static U product(U u){
        u&=mask(N);U y=((u^(u>>alpha))*Ref::kMix1)&mask(N);return ((y^(y>>beta))*Ref::kMix2)&mask(N);
    }
    static U forward(U w,int x,int z){
        U u=w^Ref::kSilver,a=product(u),b=product(u+Ref::kGolden);
        U l=a^(a>>c),hi=b^(b>>c);
        auto draw=[&](){
            U v=((rotate(l+hi,r)+l)&mask(N))>>H,t=l^hi;
            l=(rotate(l,scale(49))^t^(t<<scale(21)))&mask(N);hi=rotate(t,scale(28));return v;
        };
        auto lng=[&](){U p=draw(),q=draw();return ((p<<H)+q-((q>>(H-1))<<H))|1;};
        U aa=lng(),bb=lng();return (w^(16*(x*aa+z*bb)))&mask(N);
    }
    static U reference(U w,int x,int z){
        if constexpr(N<64)return forward(w,x,z);
        Ref rng;rng.xSetSeed(w);U a=U(rng.nextLongJ())|1,b=U(rng.nextLongJ())|1;
        return w^(16*(x*a+z*b));
    }
    Join(U d,int x,int z,bool preparePlanes=true):table(preparePlanes?1u<<(2*h):0),dec(d),cx(x),cz(z) {
        for(unsigned sig=0;sig<table.size();sig++)for(int q=0;q<R;q++){
            unsigned t=((sig&mask(h))+Ref::kMix1*q)&mask(h);
            U f=Ref::kMix2*((U(t)<<j)|(U((sig>>h)^t)<<s));
            for(int i=s;i<N;i++)table[sig][i-s]|=((f>>i)&1)<<q;
        }
        for(int ci=0;ci<2;ci++)for(int cj=0;cj<2;cj++){
            int dp=((Ref::kGolden>>m)+ci)%R,dq=((Ref::kGolden>>j)+cj)%R;
            std::array<std::map<std::tuple<unsigned,unsigned,bool>,U>,2> byCarry;
            for(int p=0;p<R;p++)for(int q=0;q<R;q++)
                byCarry[(p+dp)/R][{p^q,((p+dp)^(q+dq))%R,(q+dq)>=R}]|=U(1)<<q;
            for(int a=0;a<2;a++){
                auto& groups=byCarry[a];
                auto& dst=charts[{dp,dq,a}];
                for(auto [key,cols]:groups){auto[k,l,carry]=key;dst.push_back({k,l,carry,cols});}
            }
        }
    }
    static Anchor anchor(U outside,unsigned key,int qBias){
        U v=((outside^(outside>>alpha))&mask(j)&~(U(R-1)<<m))|(U(key)<<m);
        U y=(v*Ref::kMix1)&mask(N),yl=y&mask(j);
        U d=(yl>>s)&mask(h),t=((y>>j)+Ref::kMix1*((outside>>j)+qBias))&mask(h);
        return {((yl^(yl>>beta))&~(mask(h)<<s))*Ref::kMix2,unsigned((d<<h)|t)};
    }
    Planes mixed(Anchor a)const{
        Planes p;U carry=0;
        for(int i=0;i<s;i++)p[i]=-((a.z>>i)&1);
        for(int i=s;i<N;i++){
            U v=table[a.sig][i-s],m0=-((a.z>>i)&1);
            p[i]=m0^v^carry;carry=(m0&v)|((m0^v)&carry);
        }
        for(int i=0;i<N-c;i++)p[i]^=p[i+c];
        return p;
    }
    static Planes add(const Planes& a,const Planes& b){
        Planes o;U carry=0;
        for(int i=0;i<N;i++){U t=a[i]^b[i];o[i]=t^carry;carry=(a[i]&b[i])|(t&carry);}
        return o;
    }
    static Planes shl(const Planes& a,int k){Planes o{};for(int i=k;i<N;i++)o[i]=a[i-k];return o;}
    static Planes rol(const Planes& a,int k){Planes o;for(int i=0;i<N;i++)o[(i+k)%N]=a[i];return o;}
    static void step(Planes& a,Planes& b){
        Planes t;for(int i=0;i<N;i++)t[i]=a[i]^b[i];b=rol(t,scale(28));a=rol(a,scale(49));
        for(int i=0;i<N;i++)a[i]^=t[i]^(i>=scale(21)?t[i-scale(21)]:0);
    }
    static Planes output(const Planes& a,const Planes& b){return add(rol(add(a,b),r),a);}
    static Planes oddLong(const Planes& p,const Planes& q){
        Planes high{},low{};
        for(int i=0;i<H;i++){high[i+H]=p[i+H];low[i]=q[i+H];low[i+H]=q[N-1];}
        auto sum=add(high,low);sum[0]=~U(0);return sum;
    }
    static Planes weighted(Planes a,Planes b,int z){
        if(!z)return a;
        auto bb=add(b,shl(b,1));return add(add(a,shl(a,2)),add(bb,shl(b,2)));
    }
    static U bitAt(U base,unsigned k,int bit) {
        static const auto digits=[](){std::array<U,B> arr{};for(int i=0;i<B;i++)for(int q=0;q<R;q++)
            arr[i]|=U((q>>i)&1)<<q;return arr;}();
        if(bit>=j && bit<j+B)return digits[bit-j]^-((base>>bit)&1);
        if(bit>=m && bit<m+B)return digits[bit-m]^-(((base>>bit)^(k>>(bit-m)))&1);
        return -((base>>bit)&1);
    }
    U exactMask(Planes l,Planes h,const Planes& o0,const Planes& o2,U label,unsigned k,U members)const{
        step(l,h);auto a=oddLong(o0,output(l,h));Planes b{};
        if(cz){step(l,h);step(l,h);b=oddLong(o2,output(l,h));}
        auto v=weighted(a,b,cz);
        for(int i=0;i<N-4;i++)members&=~(v[i]^bitAt(label,k,i+4));
        return members;
    }
    void tile(U base){
        count.tiles++;U trans=(base+Ref::kGolden)&mask(N),label=base^Ref::kSilver^dec;
        int dp=(trans>>m)%R;std::array<Planes,R> left;
        for(int k=0;k<R;k++)left[k]=mixed(anchor(base,k,0));
        for(int a=0;a<2;a++){
            U pivot=((trans&~(U(R-1)<<m))+(U(a)<<(m+B)))&mask(N);
            int dq=(pivot>>j)%R;std::array<std::array<Planes,R>,2> right;
            auto& chart=charts.at({dp,dq,a});
            if(chart.empty())continue;
            for(int b=0;b<2;b++){
                U outside=((pivot&~(U(R-1)<<j))+(U(b)<<(j+B)))&mask(N);
                for(int l=0;l<R;l++)right[b][l]=mixed(anchor(outside,l,dq-b*R));
            }
            for(auto row:chart){
                count.groups++;
                auto& l=left[row.k];auto& hi=right[row.carry][row.l];
                auto o0=output(l,hi);Planes o2{};
                if(cz){auto al=l,ah=hi;step(al,ah);step(al,ah);o2=output(al,ah);}
                Planes aw{},bw{};
                for(int i=0;i<H;i++){aw[i]=o0[H+i];bw[i]=o2[H+i];}
                auto value=weighted(aw,bw,cz);
                // Subtract the high target using the two's-complement carry chain.
                U carry=~U(0); Planes diff{};
                for(int i=0;i<H-4;i++){
                    U bv=~bitAt(label,row.k,H+4+i),t=value[i]^bv;
                    diff[i]=t^carry;carry=(value[i]&bv)|(t&carry);
                }
                U pass=0;
                for(int err=cz?-5:0;err<=(cz?6:1);err++){
                    U v=row.members;
                    for(int i=0;i<H-4;i++)v &= (unsigned(err)>>i)&1?diff[i]:~diff[i];
                    pass|=v;
                }
                count.meanScreen+=std::popcount(pass);
                if(!pass)continue;
                auto seed=[&](unsigned q){return ((base|(U(row.k^q)<<m)|(U(q)<<j))^Ref::kSilver)&mask(N);};
                if(!(pass&(pass-1))){
                    ++count.single;U w=seed(std::countr_zero(pass));
                    if(forward(w,cx,cz)==dec)hits.push_back(w);
                }else{
                    ++count.dense;pass=exactMask(l,hi,o0,o2,label,row.k,pass);
                    for(;pass;pass&=pass-1)hits.push_back(seed(std::countr_zero(pass)));
                }
            }
        }
    }
};
template<int N,int B> void check(int x,int z,U seed,U limit){
    using J=Join<N,B>;seed&=mask(N);U d=J::reference(seed,x,z);J j(d,x,z);
    U base0=((seed^Ref::kSilver)&mask(N))&~J::fields,free=mask(N)&~(31|J::fields),offset=0;
    std::vector<U> expected;
    do{U base=base0^offset;j.tile(base);
        for(int p=0;p<J::R;p++)for(int q=0;q<J::R;q++){
            U w=((base|(U(p)<<J::m)|(U(q)<<J::j))^Ref::kSilver)&mask(N);
            if(J::reference(w,x,z)==d)expected.push_back(w);
        }
        offset=(offset-free)&free;
    }while(offset && j.count.tiles<limit);
    std::sort(expected.begin(),expected.end());std::sort(j.hits.begin(),j.hits.end());
    assert(j.hits==expected && std::binary_search(expected.begin(),expected.end(),seed));
    printf("%d,%d,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,",N,x,z,(unsigned long long)d,
           (unsigned long long)j.count.tiles,(unsigned long long)j.count.tiles*J::R*J::R,
           (unsigned long long)j.count.groups,(unsigned long long)j.count.meanScreen,
           (unsigned long long)j.count.single,(unsigned long long)j.count.dense,(unsigned long long)expected.size());
    for(auto w:expected)printf("%llu ",(unsigned long long)w);puts("");fflush(stdout);
}
#ifndef INDEX_LIBRARY
int main(int argc,char** argv){
    int maxn=argc>1?atoi(argv[1]):64;
    puts("n,x,z,target,tiles,candidates,groups,screen_pass,single_checks,dense_queries,matches,seeds");
    for(int z:{0,7}){int x=z?5:1;
        if(maxn>=16)check<16,3>(x,z,1000,~U(0));
        if(maxn>=20)check<20,3>(x,z,975143,~U(0));
        if(maxn>=24)check<24,4>(x,z,2718281,~U(0));
        if(maxn>=28)check<28,5>(x,z,0xdef1234,~U(0));
        if(maxn>=32)check<32,6>(x,z,0x789abcde,~U(0));
        if(maxn>=64){check<64,6>(x,z,1000,64);check<64,6>(x,z,~U(0),64);}
    }
}

#endif
