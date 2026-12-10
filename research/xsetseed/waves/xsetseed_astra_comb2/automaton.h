#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

// Eight projected words: input and translated input, both shifted words,
// offset and shifted offset, and the two incoming carry words.
using Col=std::array<int,8>;
using Signals=std::array<std::vector<int>,8>;
using Labels=uint16_t;
using Layer=std::array<Labels,64>;
struct Transition{uint8_t old,next;std::array<uint8_t,8> value;};
struct Round {
    int n,s;
    Signals vars;
    bool propagate(std::vector<int8_t>& assignment,std::vector<int>& units) const {
        const int lanes=(n+s-1)/s, origins=1<<(2*(lanes-1)), om=(1<<(lanes-1))-1;
        std::vector<Layer> forward(s+1),back(s+1);
        std::vector<std::vector<Transition>> edges(s);
        for(int e=0;e<origins;e++){
            int ini=((e&om)<<1)|((e>>(lanes-1))<<4);
            forward[0][ini]|=Labels(1u<<e);
        }
        for(int j=0;j<s;j++){
            int k=(n-1-j)/s+1,mask=(1<<k)-1;
            int nextmask=j+1==s?mask:(1<<((n-2-j)/s+1))-1;
            Col known{},value{};
            for(int w=0;w<8;w++)for(int t=0;t<k;t++){
                int lit=vars[w][j+t*s],v=assignment[std::abs(lit)];
                if(v<0)continue;
                known[w]|=1<<t;value[w]|=(v^(lit<0))<<t;
            }
            auto ok=[&](int q,int v){return (v&known[q])==value[q];};
            for(int st=0;st<64;st++)if(forward[j][st]){
                int cg=st&7,cd=st>>3;
                if(!ok(6,cg)||!ok(7,cd))continue;
                for(int o=0;o<=mask;o++)if(ok(4,o)){
                    int diff=o^cg, d=diff^(diff>>1)^cd;
                    if(!ok(5,d))continue;
                    for(int u=0;u<=mask;u++)if(ok(0,u)){
                        int h=u^diff,v=u^(u>>1),vh=h^(h>>1);
                        if(!ok(1,h)||!ok(2,v)||!ok(3,vh))continue;
                        int ng=((u&o)|((u^o)&cg))&nextmask;
                        int nd=((v&d)|((v^d)&cd))&nextmask;
                        int dest=ng|(nd<<3);
                        edges[j].push_back({(uint8_t)st,(uint8_t)dest,{(uint8_t)u,(uint8_t)h,(uint8_t)v,(uint8_t)vh,(uint8_t)o,(uint8_t)d,(uint8_t)cg,(uint8_t)cd}});
                        forward[j+1][dest]|=forward[j][st];
                    }
                }
            }
            if(edges[j].empty())return false;
        }
        bool any=false;
        for(int st=0;st<64;st++){
            int origin=(st&om)|(((st>>3)&om)<<(lanes-1));
            back[s][st]=forward[s][st]&(1u<<origin);
            any|=bool(back[s][st]);
        }
        if(!any)return false;
        for(int j=s-1;j>=0;j--){
            Col ones{},zeros{};
            for(auto& e:edges[j]){
                auto labels=forward[j][e.old]&back[j+1][e.next];
                if(!labels)continue;
                back[j][e.old]|=labels;
                for(int w=0;w<8;w++){ones[w]|=e.value[w];zeros[w]|=~e.value[w];}
            }
            for(int i=j,t=0;i<n;i+=s,t++)for(int w=0;w<8;w++){
                int lit=vars[w][i],bit=1<<t;
                if((ones[w]&zeros[w]&bit) || assignment[std::abs(lit)]>=0)continue;
                int v=bool(ones[w]&bit)^(lit<0);
                assignment[std::abs(lit)]=v;
                units.push_back(v?std::abs(lit):-std::abs(lit));
            }
        }
        return true;
    }
};
