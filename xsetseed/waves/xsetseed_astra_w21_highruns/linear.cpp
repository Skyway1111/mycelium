// All binary-linear projected-row partitions on all local strides through width nine.
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using Wide=__uint128_t;
using Row=std::array<int,16>;
using T=std::array<std::array<std::array<int,4>,16>,4>;
Wide fifth(std::uint64_t x){return Wide(x)*x*x*x*x;}
T transfers(){
    T op{};
    for(int s=0;s<4;++s) for(int m=1;m<16;++m)for(int q=0;q<4;++q)if(m>>q&1)
        for(int x=0;x<2;++x)for(int y=0;y<2;++y){
            int a=x+(s&1)+(q&1), b=y+(s>>1)+(q>>1);
            op[s][m][2*(x^y)+((a^b)&1)]|=1<<((a>>1)+2*(b>>1));
        }
    return op;
}
struct Scan {
    int L,N;T op=transfers();long long patterns=0,full_hits=0,screened=0,lines=0,hits=0;
    int minimum=1<<30;
    void audit(int s,int t,int edges){
        ++patterns;
        if(fifth(edges)<fifth(N)*N*N)++full_hits;
        if(L!=9||fifth(edges)>=fifth(2*N)*(1u<<16))return;
        ++screened;
        std::vector<int> overlap(N),seen(N,-1),nb;
        int direct=0;
        for(int v=0;v<N;++v){
            nb.clear();
            for(int x=0;x<N;++x)for(int c:{0,1})for(int e:{0,1}){
                int y=((x+s+c)^((v^x)+t+e))&(N-1);
                if(seen[y]!=v){seen[y]=v;nb.push_back(y);}
            }
            direct+=nb.size();
            for(std::size_t j=0;j<nb.size();++j)for(std::size_t i=0;i<j;++i)++overlap[nb[i]^nb[j]];
        }
        if(edges!=direct)throw std::runtime_error("edge census mismatch");
        for(int mask=1;mask<N;++mask){
            ++lines;int E=edges-overlap[mask];minimum=std::min(minimum,E);
            if(fifth(E)<fifth(N)*(1u<<16))++hits;
        }
    }
    void extend(Row count,int i,int s,int t){
        if(i==L){int edges=0;for(int j=1;j<16;++j)edges+=count[j];audit(s,t,edges);return;}
        for(int digit=0;digit<4;++digit){
            Row next{};
            for(int q=1;q<16;++q)if(count[q])
                for(int dst:op[digit][q])next[dst]+=count[q];
            extend(next,i+1,s|((digit&1)<<i),t|((digit>>1)<<i));
        }
    }
};
int main(int argc,char** argv){
    int stop=argc>1?std::stoi(argv[1]):9;
    if(stop<1||stop>9)return 1;
    std::cout<<"L,patterns,identity_hits,surviving_strides,one_dimensional_kernels_priced,kernel_hits,min_projected_incidence\n";
    for(int L=1;L<=stop;++L){Scan scan{L,1<<L};Row start{};start[15]=1;scan.extend(start,0,0,0);
        std::cout<<L<<','<<scan.patterns<<','<<scan.full_hits<<','<<scan.screened<<','<<scan.lines<<','<<scan.hits<<','<<(scan.lines?scan.minimum:0)<<'\n';
    }
}
