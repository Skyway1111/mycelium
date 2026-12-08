#include "../../gpu/common.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <omp.h>
using Wide=__uint128_t;
struct Arc{U low=0,width=0;};
struct Shore{U base;unsigned first,last;};
struct TripleAxis{
    U q;int rank;std::array<Arc,1024> first{},last{};
    TripleAxis(int k,U freq,int id):q(freq),rank(id){
        int p=64-k;U c0=q*I1<<p,c1=q*I1<<(p-27),c2=q*I1<<(p-54);
        for(int block=0;block<2;block++)for(unsigned pattern=0;pattern<1024;pattern++){
            U low=0;Wide width=0;
            for(int pos=0;pos<5&&5*block+pos<k;pos++){
                int j=5*block+pos;unsigned b=(pattern>>pos)&1,c=(pattern>>(pos+5))&1;
                U step=(c0+(b?-c1:c1)+(c?-c2:c2))<<j;
                low+=((b?c1:0)+(c?c2:0))<<j;
                if(step>>63)low+=step;width+=(step>>63)?-step:step;
            }
            (block?last:first)[pattern]={low,U(std::min(Wide(~0ull),width))};
        }
    }
    bool live()const{
        auto min=[](auto& arcs){return std::min_element(arcs.begin(),arcs.end(),[](auto a,auto b){return a.width<b.width;})->width;};
        return 2*(Wide(min(first))+min(last))+q*49392123888ull<~0ull;
    }
    bool accepts(Shore l,Shore h)const{
        auto l0=first[l.first],l1=last[l.last],h0=first[h.first],h1=last[h.last];
        Wide hw=Wide(h0.width)+h1.width,w=hw+l0.width+l1.width+q*49392123888ull;
        if(w>=~0ull)return true;
        U low=l0.low+l1.low-h0.low-h1.low-U(hw)-q*23610424336ull;
        return q*(h.base-l.base-G)-low<=U(w);
    }
};
Shore shore(U x,int k){
    int p=64-k;U d=mask(k),z=x*I2&mask(p),y=z^(z>>27)^(z>>54);
    unsigned a=(y>>(p-27))&d,b=(y>>(p-54))&d;
    return {I1*(y&~((d<<(p-27))|(d<<(p-54)))),(a&31)|((b&31)<<5),(a>>5)|((b>>5)<<5)};
}
int main(int argc,char**argv){
    if(argc!=2)return 2;int bits=std::stoi(argv[1]);if(bits<20||bits>32)return 2;
    Model m(64);U seed=934132;auto mat=random_matrix(64,seed);Basis orig{};
    for(int j=0;j<64;j++)orig[j]={1ull<<j,mat.col[j]};
    auto basis=Split(64,10,orig).axes;U plant=randword(seed);
    Pair org=Pair{m.f(plant+G),m.f(plant)}^at(basis,randword(seed)&mask(bits));
    std::ifstream palettes("palettes.txt");std::string line;
    while(std::getline(palettes,line)){
        std::istringstream in(line);int n,k;in>>n>>k;U q;int i=0;
        std::vector<TripleAxis> axes;
        while(in>>q){TripleAxis a(k,q,++i);if(a.live())axes.push_back(a);}
        for(int j=0;j<8192;j++){U u=randword(seed);
            auto l=shore(m.f(u),k),h=shore(m.f(u+G),k);
            for(auto& a:axes)if(!a.accepts(l,h))throw std::runtime_error("native triple planting");
        }
        U counts[4]{};const unsigned sizes[]={64,128,256,512};
        #pragma omp parallel for reduction(+:counts[:4]) schedule(static)
        for(U batch=0;batch<(1ull<<(bits-10));batch++){
            Pair v=org^at(basis,batch<<10);
            for(unsigned j=0;j<1024;j++){
                auto l=shore(v.l,k),h=shore(v.h,k);unsigned fail=513;
                for(auto& a:axes)if(!a.accepts(l,h)){fail=a.rank;break;}
                for(int s=0;s<4;s++)counts[s]+=fail>sizes[s];
                if(j!=1023)v=v^basis[std::countr_zero(j+1)];
            }
        }
        for(int s=0;s<4;s++){
            unsigned live=std::count_if(axes.begin(),axes.end(),[&](auto& a){return a.rank<=sizes[s];});
            std::cout<<k<<','<<sizes[s]<<','<<live<<','<<(1ull<<bits)<<','<<counts[s]<<'\n'<<std::flush;
        }
    }
}
