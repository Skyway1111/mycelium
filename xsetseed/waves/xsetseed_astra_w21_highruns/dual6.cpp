// Rectangle dual on four labeled copies of the four-dimensional cube.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using Wide=__uint128_t;
using Digit=std::array<int,16>;
using Counts=std::array<int,64>;
using Profile=std::array<int,4>;
constexpr int N=64, scale=256;
Wide eighth(Wide a){a*=a;a*=a;return a*a;}
Wide fifth(Wide a){return a*a*a*a*a;}

int original(int layer,int inner){
    int p=layer&1, odd=layer>>1;
    int gray=(odd^p)|(inner<<1)|((p^(std::popcount(unsigned(inner))&1))<<5);
    int raw=gray;while(gray>>=1)raw^=gray;
    return raw;
}

int main(){
    constexpr int w=85,a=6,b=33,c=5,d=16;
    std::uint64_t physical[N]{};
    for(int x=0;x<N;++x)for(int y=0;y<N;++y)
        for(int i:{0,1})for(int j:{0,1})physical[x^y]|=std::uint64_t(1)<<(((x+i)^(y+j))&63);
    int id[4][4]{},ball[4][4]{};
    for(int i=0;i<4;++i)for(int j=0;j<4;++j){
        bool cross=(i^j)&1, l=i>>1,r=j>>1;
        if(!cross)id[i][j]=l!=r?a:(l?c:w);
        else ball[i][j]=l!=r?b:(l?d:0);
    }
    for(int i=0;i<4;++i)for(int x=0;x<16;++x){
        int sum=0;
        for(int j=0;j<4;++j)for(int y=0;y<16;++y){
            int v=id[i][j]*(x==y)+ball[i][j]*(std::popcount(unsigned(x^y))<=1);
            if(v && !(physical[original(i,x)]>>original(j,y)&1))
                throw std::logic_error("positive mass outside physical graph");
            sum+=v;
        }
        if(sum!=scale)throw std::logic_error("incorrect marginal");
    }
    int cap[65][65]{};
    for(int i=1;i<=64;++i)for(int j=1;j<=64;++j){
        int lo=0,hi=N*scale+1;
        Wide rhs=eighth(scale)*fifth(i*j);
        while(hi-lo>1){
            int m=(lo+hi)/2;
            if(eighth(m)*N*N<=rhs)lo=m;else hi=m;
        }
        cap[i][j]=lo;
    }
    std::vector<int> masks{0,1};
    for(int h:{1,2,4,8}){
        std::vector<int> next;
        for(int x:masks)for(int y:masks)if(!(y&~x))next.push_back(x|(y<<h));
        masks.swap(next);
    }
    std::array<int,17> by_size{};
    int bound[17][17]{};
    for(int mask:masks){
        int k=std::popcount(unsigned(mask));Digit arr{};
        for(int x=0;x<16;++x){
            arr[x]=(mask>>x)&1;
            for(int j=0;j<4;++j)arr[x]+=(mask>>(x^(1<<j)))&1;
        }
        ++by_size[k];std::sort(arr.rbegin(),arr.rend());
        for(int j=0,sum=0;j<16;++j){sum+=arr[j];bound[k][j+1]=std::max(bound[k][j+1],sum);}
    }
    std::array<Digit,17> upper{};
    for(int k=0;k<=16;++k){
        for(int j=0;j<16;++j)upper[k][j]=bound[k][j+1]-bound[k][j];
        std::sort(upper[k].rbegin(),upper[k].rend());
    }
    auto excess=[&](Counts scores,int k){
        std::sort(scores.rbegin(),scores.rend());
        for(int j=0,sum=0;j<64;++j){sum+=scores[j];if(sum>cap[k][j+1])return j+1;}
        return 0;
    };
    long long certified=0;
    for(int z=0;z<17*17*17*17;++z){
        Profile p{};int k=0;long long multiplicity=1;
        for(int i=0,u=z;i<4;++i,u/=17){p[i]=u%17;k+=p[i];multiplicity*=by_size[p[i]];}
        Counts ceiling{};
        for(int j=0;j<4;++j)for(int x=0;x<16;++x)for(int i=0;i<4;++i)
            ceiling[16*j+x]+=id[i][j]*(x<p[i])+ball[i][j]*upper[p[i]][x];
        if(excess(ceiling,k))throw std::logic_error("integer rectangle inequality failed");
        certified+=multiplicity;
    }
    if(certified!=168ll*168*168*168)throw std::logic_error("incomplete compressed enumeration");
    std::cout<<"row weights "<<w<<' '<<a<<' '<<b<<' '<<c<<' '<<d<<" / "<<scale<<"\n"
             <<"83521 cardinality profiles, "<<certified<<" compressed left sets, all rectangle bounds passed\n";
}
