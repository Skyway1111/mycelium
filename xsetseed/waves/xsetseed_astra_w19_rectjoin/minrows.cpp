// Exact minimum neighbor degree for every stride. Cache Pareto frontiers of suffix vectors.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>
using Vec=std::array<unsigned short,16>;
using Front=std::vector<Vec>;
unsigned char tr[4][16][2][2]{};
Front prepend(const Front& old,int g){
    Front out;
    for(const auto& v:old) for(int x:{0,1}){
        Vec w{};
        for(int q=1;q<16;++q)w[q]=v[tr[g][q][x][0]]+v[tr[g][q][x][1]];
        auto le=[](const Vec& a,const Vec& b){
            if(a[15]>b[15])return false;
            for(int i=1;i<15;++i)if(a[i]>b[i])return false;
            return true;
        };
        if(std::any_of(out.begin(),out.end(),[&](const auto& u){return le(u,w);}))continue;
        std::erase_if(out,[&](const auto& u){return le(w,u);});
        out.push_back(w);
    }
    std::sort(out.begin(),out.end());return out;
}
int main(int argc,char**argv){
    bool enumerate=argc==3 && std::string(argv[1])=="--list";
    int limit=enumerate?std::atoi(argv[2]):argc==2?std::atoi(argv[1]):12;
    if(limit<2||limit>12)return 1;
    for(int g=0;g<4;++g)for(int q=1;q<16;++q)for(int c=0;c<4;++c)if(q>>c&1)
        for(int x:{0,1})for(int y:{0,1}){
            int s=x+(g&1)+(c&1),t=y+(g>>1)+(c>>1);
            tr[g][q][x^y][(s^t)&1]|=1<<((s>>1)|((t>>1)<<1));
        }
    Vec end{};end.fill(1);end[0]=0;
    std::vector<Front> active{Front{end}};
    std::vector<unsigned> states{0};
    std::vector<unsigned char> earlier{0};
    if(enumerate)std::cout<<"first_stride,second_stride,min_row_degree,direct_marker,subblock_or_midpoint\n";
    else std::cout<<"L,qualifying_any_marker,qualifying_union,smallest_min_degree,largest_min_degree,frontiers,max_width\n";
    for(int l=1;l<=limit;++l){
        std::map<Front,unsigned> index;
        std::vector<std::array<unsigned,4>> step(active.size());
        for(size_t i=0;i<active.size();++i)for(int g=0;g<4;++g){
            auto f=prepend(active[i],g);
            step[i][g]=index.try_emplace(std::move(f),unsigned(index.size())).first->second;
        }
        active.clear();active.resize(index.size());
        while(!index.empty()){auto node=index.extract(index.begin());active[node.mapped()]=std::move(node.key());}
        int low=1<<l,high=0;size_t width=0;
        std::vector<unsigned> deg(active.size());
        for(size_t j=0;j<active.size();++j){
            unsigned d=1u<<l;
            for(auto& v:active[j])d=std::min(d,unsigned(v[15]));
            deg[j]=d;low=std::min(low,int(d));high=std::max(high,int(d));width=std::max(width,active[j].size());
        }
        unsigned direct=0,combined=0;
        std::vector<unsigned> next(4*states.size());std::vector<unsigned char> good(next.size());
        for(unsigned w=0;w<next.size();++w){
            next[w]=step[states[w>>2]][w&3];
            std::uint64_t d=deg[next[w]];
            bool any=d*d*d*d*d<(std::uint64_t(1)<<(2*l));
            bool covered=earlier[w>>2]||earlier[w&(states.size()-1)];
            if(l==7){
                unsigned base=w&3,change=((w>>10)&3)^base;
                bool same=true;
                for(int j=1;j<5;++j)if(((w>>(2*j))&3)!=base)same=false;
                covered|=same&&(change==0||change==3);
            }
            direct+=any;combined+=(good[w]=any||covered);
            if(enumerate && l==limit && good[w]){
                unsigned s=0,t=0;
                for(int j=0;j<l;++j){s|=((w>>(2*j))&1)<<j;t|=((w>>(2*j+1))&1)<<j;}
                std::cout<<s<<','<<t<<','<<d<<','<<any<<','<<covered<<'\n';
            }
        }
        assert(low==l+1);
        if(!enumerate && l>=2)std::cout<<l<<','<<direct<<','<<combined<<','<<low<<','<<high<<','<<active.size()<<','<<width<<std::endl;
        states.swap(next);earlier.swap(good);
    }
}
