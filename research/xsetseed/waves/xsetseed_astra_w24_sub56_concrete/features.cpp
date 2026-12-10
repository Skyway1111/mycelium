#include "../../gpu/common.hpp"
#include <numeric>
#include <iostream>
#include <string>
using I128=__int128_t;
std::string number(I128 x){std::string s;do{s+=char('0'+x%10);x/=10;}while(x);return {s.rbegin(),s.rend()};}
constexpr std::array<unsigned,3> qs{15289,304715,926883};
constexpr U bound24=24696061944ull,center24=G+1085637608ull;
struct Law {
    int period;
    U total;
    std::vector<U> pref;
    Law(int k,int e):period(1<<(5+k-e)),pref(period+1){
        int H=1<<(27-k),f=1<<(10-k),shift=32+e-k;
        for(int i=0;i<f;i++)for(int j=0;j<H;j++){
            U v=I1*(U(i)+(U(j)<<10));
            pref[1+((v>>shift)&(period-1))]++;
        }
        std::partial_sum(pref.begin(),pref.end(),pref.begin());total=pref.back();
        if(total!=U(H)*f)throw std::runtime_error("unary mass");
    }
    U below(U n)const{return (n/period)*total+pref[n&(period-1)];}
};
using Shape=std::array<int,3>;
struct Axis {unsigned q,b,c,r,off;bool saturated;};
std::array<Axis,3> makeAxes(int k,int e){
    U m=1ull<<(64-k),M=m<<e;int shift=32+e-k;
    std::array<Axis,3> axes{};
    for(int f=0;f<3;f++){
        U q=qs[f];auto coefficient=[&](int sh){return ((q*I1<<(64-k-sh))+m/2)>>(64-k);};
        U a1=(q*I1<<(64-k-27))&(m-1),a2=(q*I1<<(64-k-54))&(m-1);
        U rad=q*bound24+mask(k)*(std::min(a1,m-a1)+std::min(a2,m-a2));
        U r=(rad>>shift)+q+3;
        axes[f]={unsigned(q),unsigned(coefficient(27)&mask(e)),unsigned(coefficient(54)&mask(e)),unsigned(r),unsigned((q*center24)>>shift),r>=(1ull<<31)};
    }return axes;
}
int idx(Shape p,Shape n){return (p[0]*n[1]+p[1])*n[2]+p[2];}
std::vector<U> histogram(Shape n,std::array<Axis,3> ax,const Law& law,int e,bool right){
    std::array<unsigned,3> offset{};
    for(int i=0;i<3;i++)if(right)offset[i]=ax[i].r-ax[i].off;
    int levels=1<<e;Shape fine=n;
    for(auto& v:fine)v=std::lcm(v,levels);
    std::vector<U> raw(fine[0]*fine[1]*fine[2]),hist(n[0]*n[1]*n[2]);Shape p{};
    std::array<U,3> edge{},den{},next{};
    for(int i=0;i<3;i++){
        p[i]=(U(offset[i])*fine[i])>>32;den[i]=U(qs[i])*fine[i];
        edge[i]=((U(p[i])+1)<<32)-U(offset[i])*fine[i];
        next[i]=(edge[i]+den[i]-1)/den[i];
    }
    U pos=0,lastWeight=0;
    while(pos<(1ull<<32)){
        pos=std::min({next[0],next[1],next[2],1ull<<32});
        U weight=law.below(pos);raw[idx(p,fine)]+=weight-lastWeight;lastWeight=weight;
        for(int i=0;i<3;i++)if(next[i]==pos){
            if(++p[i]==fine[i])p[i]=0;edge[i]+=1ull<<32;next[i]=(edge[i]+den[i]-1)/den[i];
        }
    }
    std::vector<U> nextMass(raw.size());
    for(int channel=0;channel<2;channel++)for(int bit=0;bit<e;bit++){
        Shape d{};for(int i=0;i<3;i++) d[i]=(((channel?ax[i].c:ax[i].b)<<bit)*(fine[i]/levels))%fine[i];
        for(int x=0;x<fine[0];x++)for(int y=0;y<fine[1];y++)for(int z=0;z<fine[2];z++){
            Shape src{(x+fine[0]-d[0])%fine[0],(y+fine[1]-d[1])%fine[1],(z+fine[2]-d[2])%fine[2]};
            int at=idx({x,y,z},fine);nextMass[at]=raw[at]+raw[idx(src,fine)];
        }
        raw.swap(nextMass);
    }
    for(int x=0;x<fine[0];x++)for(int y=0;y<fine[1];y++)for(int z=0;z<fine[2];z++)
        hist[idx({x/(fine[0]/n[0]),y/(fine[1]/n[1]),z/(fine[2]/n[2])},n)]+=raw[idx({x,y,z},fine)];
    if(std::accumulate(hist.begin(),hist.end(),0ull)!=law.below(1ull<<32)*levels*levels)
        throw std::runtime_error("histogram normalization");
    return hist;
}
int main(int argc,char** argv)try{
    if(argc!=3)return 2;int k=std::stoi(argv[1]),e=std::stoi(argv[2]);
    if(k<5||k>10||e<1||e>4)return 2;
    Law law(k,e);auto ax=makeAxes(k,e);
    for(int D:{256,512}){
        int group=1<<(2*(e-1)),b=D/(4*group);
        auto spanFor=[&](int i,int n){return ax[i].saturated?n-1:int(std::min(U(n-1),(2ull*ax[i].r*n+0xffffffffull)>>32));};
        Shape fixed{2*b,b,b},best{};
        int budget=D/group;
        if(budget<3)continue;
        double least=2;int memory=0;
        auto valid=[&](int n){return n==1||(n%2==0&&((n<(1<<e))?std::has_single_bit(unsigned(n)):n%(1<<e)==0));};
        for(int i=1;i<budget;i++)if(valid(i))
          for(int j=1;i+j<budget;j++)if(valid(j))
            for(int h=1;i+j+h<=budget;h++)if(valid(h)){
                double score=double((spanFor(0,i)+1)*(spanFor(1,j)+1)*(spanFor(2,h)+1))/(i*j*h);
                if(score<least||(score==least&&i+j+h<memory)){least=score;best={i,j,h};memory=i+j+h;}
            }
        for(int tuning=0;tuning<=1;tuning++){
        Shape n=tuning?best:fixed,span{};
        if(!n[1])continue;
        for(int i=0;i<3;i++)span[i]=spanFor(i,n[i]);
        auto left=histogram(n,ax,law,e,false),right=histogram(n,ax,law,e,true);
        U total=std::accumulate(right.begin(),right.end(),0ull);
        for(int i=0;i<3;i++){
            std::vector<U> sums(left.size());Shape p{};
            int j=(i+1)%3,h=(i+2)%3;
            for(p[j]=0;p[j]<n[j];p[j]++)for(p[h]=0;p[h]<n[h];p[h]++){
                U window=0;for(int t=0;t<=span[i];t++){p[i]=(n[i]-t)%n[i];window+=left[idx(p,n)];}
                for(int u=0;u<n[i];u++){
                    p[i]=u;sums[idx(p,n)]=window;
                    p[i]=(u+n[i]-span[i])%n[i];window-=left[idx(p,n)];
                    p[i]=(u+1)%n[i];window+=left[idx(p,n)];
                }
            }
            left.swap(sums);
        }
        I128 sum=0;for(size_t j=0;j<left.size();j++)sum+=I128(left[j])*right[j];
        std::cout<<k<<','<<e<<','<<D<<','<<tuning<<','<<n[0]<<','<<n[1]<<','<<n[2]<<','<<span[0]<<','<<span[1]<<','<<span[2]<<','<<number(I128(total)*total)<<','<<number(sum)<<'\n'<<std::flush;
        }
    }
    return 0;
}catch(const std::exception& x){std::cerr<<x.what()<<'\n';return 1;}
