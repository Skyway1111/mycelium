#include "../../gpu/common.hpp"
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>

using Wide=unsigned __int128;
std::string dec(Wide a){
    std::string s;do{s.push_back(char('0'+a%10));a/=10;}while(a);
    return {s.rbegin(),s.rend()};
}
constexpr U halfPeriod=1ull<<27,period=1ull<<37;
struct Rank {
    std::vector<U> bits;
    std::vector<unsigned> cumulative;
    unsigned length;
    explicit Rank(int k):bits(halfPeriod/64),length(1u<<(27-k)){
        for(U j=0;j<length;j++){U word=I1*j&(halfPeriod-1);bits[word/64]|=1ull<<(word%64);}
        cumulative.resize(bits.size()+1);
        for(size_t i=0;i<bits.size();i++)cumulative[i+1]=cumulative[i]+std::popcount(bits[i]);
        if(cumulative.back()!=length)throw std::runtime_error("nonunique residues");
    }
    U prefix(U a)const{
        U stop=(a+1023)>>10;
        if(stop==halfPeriod)return length;
        return cumulative[stop>>6]+std::popcount(bits[stop>>6]&((1ull<<(stop&63))-1));
    }
    U below(U t,U shift)const{
        U z=t&(period-1),r=shift&(period-1);
        return (t>>37)*length+prefix((z-r)&(period-1))+(r&&z>=r?length:0)-prefix((-r)&(period-1));
    }
};
struct Sweep {
    U q,bins,m,change=0,step=0,cell=0;
    void advance(){
        if(bins==1){change=m;return;}
        cell=step%bins;++step;U w=m/bins;
        change=U((Wide(step)*w+q-1)/q);
        if(change>m)change=m;
    }
};
int main(int argc,char**argv)try{
    if(argc!=2)throw std::runtime_error("grid phase file");
    std::ifstream f(argv[1]);int k;std::array<U,3> q,B,R;
    while(f>>k>>q[0]>>B[0]>>R[0]>>q[1]>>B[1]>>R[1]>>q[2]>>B[2]>>R[2]){
        U m=1ull<<(64-k),symbols=1ull<<std::max(0,10-k);
        U size=B[0]*B[1]*B[2];Rank rank(k);
        std::vector<U> counts[2]={std::vector<U>(size*symbols),std::vector<U>(size*symbols)};
        std::vector<U> previous[2]={std::vector<U>(symbols),std::vector<U>(symbols)};
        std::array<Sweep,3> axes;
        for(unsigned j=0;j<3;j++)axes[j]={q[j],B[j],m};
        U at=0,events=0;
        while(at<m){
            for(auto& a:axes)if(a.change==at)a.advance();
            U end=std::min({axes[0].change,axes[1].change,axes[2].change});
            U slot=(axes[0].cell*B[1]+axes[1].cell)*B[2]+axes[2].cell;
            for(int side=0;side<2;side++)for(U x=0;x<symbols;x++){
                U stop=rank.below(end,I1*x-(side?G:0));auto &last=previous[side][x];
                if(stop<last)throw std::runtime_error("prefix reversal");
                counts[side][slot*symbols+(I1*x&(symbols-1))]+=stop-last;last=stop;
            }
            at=end;++events;
        }
        U unary=symbols*rank.length*rank.length;
        for(auto &row:counts)if(std::accumulate(row.begin(),row.end(),0ull)!=unary)throw std::runtime_error("grid mass error");
        std::vector<bool> allowed(symbols*symbols);
        for(U x=0;x<symbols;x++)for(U y=0;y<symbols;y++)for(unsigned j=0;j<=1;j++)
            allowed[(x^y)*symbols+(((x+G)^(y+(G>>30)+j))&(symbols-1))]=true;
        Wide grid=0,both=0;U probes=1;
        for(unsigned i=0;i<3;i++)probes*=std::min(2*R[i]+1,B[i]);
        std::vector<U> tiled=counts[0],buffer(tiled.size());
        U spacing=symbols;
        for(int dimension=2;dimension>=0;dimension--){
            U b=B[dimension],r=R[dimension];
            for(U group=0;group<size*symbols;group+=b*spacing)for(U col=0;col<spacing;col++){
                U sum=0;
                if(2*r+1>=b){
                    for(U j=0;j<b;j++)sum+=tiled[group+col+j*spacing];
                    for(U j=0;j<b;j++)buffer[group+col+j*spacing]=sum;
                }else{
                    for(U j=0;j<=2*r;j++)sum+=tiled[group+col+((j-r)&(b-1))*spacing];
                    for(U j=0;j<b;j++){
                        buffer[group+col+j*spacing]=sum;
                        sum-=tiled[group+col+((j-r)&(b-1))*spacing];
                        sum+=tiled[group+col+((j+r+1)&(b-1))*spacing];
                    }
                }
            }
            tiled.swap(buffer);spacing*=b;
        }
        for(U j=0;j<size;j++)for(U x=0;x<symbols;x++)for(U y=0;y<symbols;y++){
            Wide w=Wide(tiled[j*symbols+x])*counts[1][j*symbols+y];
            grid+=w;if(allowed[x*symbols+y])both+=w;
        }
        std::cout<<k<<','<<probes<<','<<dec(Wide(unary)*unary)<<','<<dec(grid)<<','<<dec(both)<<','<<events<<'\n';
    }
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
