#pragma once
#include "automaton.h"
#include <bit>
#include <optional>

// A column cache is keyed by all observed bit masks and values in that column.
// Forward and backward labels are independent at a cut; their shared origin
// labels enforce the two lane-boundary carries.
class CachedRound{
    struct Arc{uint8_t src,dst;uint32_t word;};
    struct Column{
        uint32_t mask=~0u,val=~0u;
        std::vector<Arc> base,active;
    };
    Round r;
    std::vector<Column> col;
    std::vector<Layer> forward,backward;
    bool seeded=false;
public:
    uint64_t rebuilt=0,reused=0;
    void init(const Round& definition){
        r=definition;col.resize(r.s);forward.resize(r.s+1);backward.resize(r.s+1);
        int q=(r.n+r.s-1)/r.s,om=(1<<(q-1))-1,origins=1<<(2*(q-1));
        for(int e=0;e<origins;e++)forward[0][((e&om)<<1)|((e>>(q-1))<<4)]|=1u<<e;
        for(int e=0;e<64;e++)backward[r.s][e]=1u<<((e&om)|(((e>>3)&om)<<(q-1)));
        for(int j=0;j<r.s;j++){
            int k=(r.n-1-j)/r.s+1,m=(1<<k)-1,next=j+1==r.s?m:(1<<((r.n-2-j)/r.s+1))-1;
            uint32_t const_mask=0,const_val=0;
            for(int i=j,t=0;i<r.n;i+=r.s,t++)for(int w=0;w<8;w++)if(abs(r.vars[w][i])==1){
                uint32_t bit=1u<<(3*w+t);const_mask|=bit;if(r.vars[w][i]>0)const_val|=bit;
            }
            for(int cg=0;cg<=m;cg++)for(int cd=0;cd<=m;cd++)for(int o=0;o<=m;o++)for(int u=0;u<=m;u++){
                int diff=o^cg,h=u^diff,v=u^(u>>1),vh=h^(h>>1),d=v^vh^cd;
                int ng=((u&o)|((u^o)&cg))&next,nd=((v&d)|((v^d)&cd))&next;
                Col w{u,h,v,vh,o,d,cg,cd};uint32_t packed=0;
                for(int a=0;a<8;a++)packed|=uint32_t(w[a])<<(3*a);
                if((packed&const_mask)==const_val)col[j].base.push_back({uint8_t(cg|(cd<<3)),uint8_t(ng|(nd<<3)),packed});
            }
        }
    }
    bool propagate(std::vector<int8_t>& state,std::vector<int>& units,bool project=true){
        int first=r.s,last=-1;
        for(int j=0;j<r.s;j++){
            uint32_t mask=0,val=0;
            for(int i=j,t=0;i<r.n;i+=r.s,t++)for(int w=0;w<8;w++){
                int l=r.vars[w][i],v=state[abs(l)];
                if(v<0)continue;
                uint32_t bit=1u<<(3*w+t);mask|=bit;if(v^(l<0))val|=bit;
            }
            auto& c=col[j];
            if(seeded && c.mask==mask && c.val==val){reused++;continue;}
            rebuilt++;first=std::min(first,j);last=j;c.mask=mask;c.val=val;c.active.clear();
            for(auto e:c.base)if((e.word&mask)==val)c.active.push_back(e);
        }
        seeded=true;
        for(int j=first;j<r.s;j++){
            forward[j+1].fill(0);
            for(auto e:col[j].active)forward[j+1][e.dst]|=forward[j][e.src];
        }
        for(int j=last;j>=0;j--){
            backward[j].fill(0);
            for(auto e:col[j].active)backward[j][e.src]|=backward[j+1][e.dst];
        }
        bool ok=false;
        for(int i=0;i<64;i++)if(forward[0][i]&backward[0][i]){ok=true;break;}
        if(!ok || !project)return ok;
        for(int j=0;j<r.s;j++){
            uint32_t ones=0,zeros=0;
            for(auto e:col[j].active)if(forward[j][e.src]&backward[j+1][e.dst]){
                ones|=e.word;zeros|=~e.word;
            }
            for(int i=j,t=0;i<r.n;i+=r.s,t++)for(int w=0;w<8;w++){
                uint32_t bit=1u<<(3*w+t);int l=r.vars[w][i];
                if((ones&zeros&bit)||state[abs(l)]>=0)continue;
                int v=bool(ones&bit)^(l<0);state[abs(l)]=v;units.push_back(v?abs(l):-abs(l));
            }
        }
        return true;
    }
};

using Wide=__uint128_t;
struct Equation{Wide unknown,original;bool b;int pivot=-1;};
struct LinearRow{Wide mask;bool b;};
inline int first_bit(Wide w){return uint64_t(w)?std::countr_zero(uint64_t(w)):64+std::countr_zero(uint64_t(w>>64));}
class ReversibleGauss{
    std::vector<Equation> table,history;
    std::vector<int> trail;
    Wide known=0,value=0;
    void pivot(int i){
        auto& row=table[i];
        if(!row.unknown){row.pivot=-1;return;}
        row.pivot=first_bit(row.unknown);Wide p=Wide(1)<<row.pivot;
        for(int j=0;j<int(table.size());j++)if(j!=i && (table[j].unknown&p)){
            auto& x=table[j];x.unknown^=row.unknown;x.original^=row.original;x.b^=row.b;
        }
    }
public:
    uint64_t pushes=0,pops=0;
    void init(const std::vector<LinearRow>& rows){
        for(auto r:rows)table.push_back({r.mask,r.mask,r.b,-1});
        for(int i=0;i<int(table.size());i++)pivot(i);
        history.reserve(2*rows.size()*rows.size());
    }
    const std::vector<Equation>& restrict_to(Wide mask,Wide val){
        while((known&~mask)||((value^val)&known&mask)){
            int j=trail.back();trail.pop_back();Wide bit=Wide(1)<<j;
            size_t old=history.size()-table.size();
            std::copy(history.begin()+old,history.end(),table.begin());history.resize(old);
            known&=~bit;value&=~bit;pops++;
        }
        for(Wide todo=mask&~known;todo;todo&=todo-1){
            int j=first_bit(todo);Wide bit=Wide(1)<<j;bool b=bool(val&bit);int orphan=-1;
            history.insert(history.end(),table.begin(),table.end());trail.push_back(j);
            for(int i=0;i<int(table.size());i++)if(table[i].unknown&bit){
                auto& row=table[i];row.unknown^=bit;row.b^=b;if(row.pivot==j)orphan=i;
            }
            if(orphan>=0)pivot(orphan);
            known|=bit;if(b)value|=bit;pushes++;
        }
        return table;
    }
};
