#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string_view>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using U = uint64_t;
using V = std::vector<U>;
using Pair = std::array<U,2>;
using Clock = std::chrono::steady_clock;
static U mask(int b) { return b == 64 ? ~U(0) : (U(1)<<b)-1; }
static U undo(U v, int b) {
    for (int s=b;s<64;s*=2) v ^= v>>s;
    return v;
}
static U inv(U a) {
    U x=a;
    for (int j=0;j<6;j++) x *= 2-a*x;
    return x;
}
struct Counts {
    U tables=0, table_terms=0, table_comparisons=0, probes=0, search_comparisons=0;
    U directory_rows=0,directory_bins=0,directory_queries=0;
    U normalized_hits=0, representatives=0, records=0, grid_tables=0, grid_steps=0;
    U inserted=0, lookups=0, postings=0, candidates=0, sort_equal_checks=0;
    U oracle_completions=0, oracle_chart_pairs=0, oracle_seeds=0, oracle_witnesses=0;
    U tiles=0, ex=0, det=0, seeds=0, max_degree=0, partial_terms=0, probe_build_comparisons=0;
    U carry_groups=0,carry_blocks=0,carry_keys=0,carry_sort=0,carry_lookups=0,carry_comparisons=0,carry_pairs=0;
    double reporter_seconds=0, oracle_seconds=0;
};
struct Mixer {
    int n,k,a,b;
    U I,J,K1,K2,G,W,word;
    Mixer(int n,int k,U i,U j,U g):n(n),k(k),a((30*n+32)/64),b((27*n+32)/64),
        I(i),J(j),K1(inv(i)),K2(inv(j)),G(g),W(2*mask(n-a)),word(mask(n)) {}
    U mix(U u) const {
        u &= word;
        U y=K1*(u^(u>>a)) & word;
        return K2*(y^(y>>b)) & word;
    }
    U v(U raw) const { return I*undo(J*raw & word,b) & word; }
    U circ(U x) const { return std::min(x&word,-x&word); }
    U base(U raw,int d) const { return J*raw & mask(n-d); }
    U profile(U y,int d) const {
        U z=0;
        for(int i=0;i<d;i++){
            U u=U(1)<<(n-d+i);
            z |= U(bool(y&(u>>b)) + 2*bool(y&(u>>(2*b)))) << (2*i);
        }
        return z;
    }
    U weight(int d,int i,int type) const {
        U t=U(1)<<(n-d+i),x=t>>b,y=t>>(2*b);
        return I*(t+((type&1)?-x:x)+((type&2)?-y:y)) & word;
    }
};
struct Chart {
    Pair base;
    std::vector<Pair> p,q,z,rows;
    static std::vector<Pair> span(const std::vector<Pair>& basis) {
        std::vector<Pair> ans(1);
        for(auto a:basis){
            size_t m=ans.size();
            ans.resize(2*m);
            for(size_t i=0;i<m;i++) ans[m+i]={ans[i][0]^a[0],ans[i][1]^a[1]};
        }
        return ans;
    }
};
struct Tile {
    int k,N;
    std::array<V,2> own,send;
    Tile(const Mixer& m,const std::vector<Pair>& p,const std::vector<Pair>& q,Pair base):
         k(m.k),N(1<<k) {
        for(const auto& v:p){own[0].push_back(base[0]^v[0]);send[0].push_back(v[1]);}
        for(const auto& v:q){own[1].push_back(base[1]^v[1]);send[1].push_back(v[0]);}
    }
    Pair actual(int p,int q) const {return {own[0][p]^send[1][q],own[1][q]^send[0][p]};}
};
struct Term { U value,code; };
struct Shapes { U key=0,swap=0,equal=0; };
static Shapes shapes(U left,U right,int start,int end) {
    Shapes s;
    for(int i=start;i<end;i++){
        int a=(left>>(2*i))&3,b=(right>>(2*i))&3;
        if(a>b) {std::swap(a,b);s.swap |= U(1)<<i;}
        if(a==b) s.equal |= U(1)<<i;
        s.key |= U(a+4*b)<<(4*(i-start));
    }
    return s;
}
using Terms=std::vector<Term>;
struct Lookup { Terms terms; std::vector<uint32_t> starts; int shift=0; };
// The low code says which sorted unary weights were used. High codes drop out at emission.
static Terms products(const Terms& a,const Terms& b,U word) {
    Terms out;
    out.reserve(a.size()*b.size());
    for(auto x:a) for(auto y:b) out.push_back({(x.value+y.value)&word,x.code|y.code});
    return out;
}
struct Profiles {
    const Mixer& m;
    Counts& c;
    int d,t,low;
    std::unordered_map<U,Lookup> cache;
    Profiles(const Mixer& m,Counts& c,int d,int t,int low):m(m),c(c),d(d),t(t),low(low){}
    Terms make(U key,int start,int end,bool stored) {
        Terms out{{0,0}};
        int i=start;
        while(i<end){
            // Retain a signed block in one place. Boundaries may cut a partial block.
            int e=(i<low) ? std::min(end,low) : std::min(end,i+11);
            Terms block{{0,0}};
            for(int j=i;j<e;j++){
                int letter=(key>>(4*(j-start)))&15;
                int a=letter&3,b=letter>>2;
                U wa=m.weight(d,j,a),wb=m.weight(d,j,b);
                U x=j<low ? U(1)<<j : 0, y=j<low ? U(1)<<(j+d) : 0;
                Terms one{{0,0},{wa,x},{(wa+wb)&m.word,x|y}};
                if(a!=b) one.push_back({wb,y});
                block=products(block,one,m.word);
            }
            if(i>=low) {
                std::sort(block.begin(),block.end(),[&](Term x,Term y){
                    (stored ? c.table_comparisons : c.probe_build_comparisons)++;
                    return x.value<y.value;
                });
                block.erase(std::unique(block.begin(),block.end(),[&](Term x,Term y){
                    c.sort_equal_checks++;return x.value==y.value;
                }),block.end());
            }
            out=products(out,block,m.word);
            i=e;
        }
        return out;
    }
    const Lookup& table(U key) {
        auto [it,fresh]=cache.try_emplace(key);
        if(fresh) {
            c.tables++;
            auto& lookup=it->second;
            auto& terms=lookup.terms;
            terms=make(key,0,t,true);
            if(!(low==0 && t<=11)) std::sort(terms.begin(),terms.end(),[&](Term x,Term y){
                c.table_comparisons++;return x.value<y.value;
            });
            c.table_terms+=terms.size();
            if(terms.size()>=4096 && terms.size()<=std::numeric_limits<uint32_t>::max()){
                int bits=std::min({24,m.n,int(std::bit_width(terms.size()))-1});
                lookup.shift=m.n-bits;
                lookup.starts.resize((size_t(1)<<bits)+1);
                for(auto item:terms) lookup.starts[(item.value>>lookup.shift)+1]++;
                for(size_t i=1;i<lookup.starts.size();i++) lookup.starts[i]+=lookup.starts[i-1];
                c.directory_rows+=terms.size();c.directory_bins+=lookup.starts.size()-1;
            }
        }
        return it->second;
    }
    template<class Sink> bool visit(const Lookup& lookup,U center,bool first,Sink emit) {
        const Terms& table=lookup.terms;
        auto range=[&](U l,U h) {
            auto begin=table.begin(),end=table.end();
            if(!lookup.starts.empty()){
                size_t slot=l>>lookup.shift;
                begin=table.begin()+lookup.starts[slot]; end=table.begin()+lookup.starts[slot+1];
                c.directory_queries++;
            }
            auto it=std::lower_bound(begin,end,l,[&](Term v,U key){
                c.search_comparisons++;return v.value<key;
            });
            for(;it!=table.end();++it){
                c.search_comparisons++;
                if(it->value>h) break;
                c.normalized_hits++;
                emit(it->code);
                if(first) return true;
            }
            return false;
        };
        U lo=(center-m.W)&m.word,hi=(center+m.W)&m.word;
        if(lo<=hi) return range(lo,hi);
        if(range(lo,m.word) && first) return true;
        return range(0,hi);
    }
};
// Read only reached profiles. The stored and unstored halves use the same fixed normal form.
using Edges=std::unordered_set<int>;
template<class Emit> static void coarse(const Mixer& m,U wl,U wh,Profiles& prof,Counts& c,Emit emit) {
    int d=prof.d,t=prof.t;
    U lowmask=mask(prof.low);
    U yl=undo(wl,m.b),yh=undo(wh,m.b);
    U a=m.profile(yl,d),b=m.profile(yh,d);
    auto small=shapes(a,b,0,t),rest=shapes(a,b,t,d);
    const Lookup& tab=prof.table(small.key);
    Terms queries=prof.make(rest.key,t,d,false);
    c.partial_terms+=queries.size();
    U swap=small.swap|rest.swap,eq=small.equal|rest.equal;
    U baseline=m.I*(yh-undo(wl|(mask(d)<<(m.n-d)),m.b))-m.G;
    for(auto q:queries){
        c.probes++;
        prof.visit(tab,-baseline-q.value,false,[&](U prefix){
            U code=prefix|q.code;
            U first=code&lowmask,second=(code>>d)&lowmask;
            U variation=eq&(first^second)&lowmask;
            U l=(first^((first^second)&swap))&lowmask,h=(first^second^l)&lowmask;
            for(U sub=variation;;sub=(sub-1)&variation) {
                emit((~(l^sub))&lowmask,(h^sub)&lowmask);
                c.representatives++;
                if(!sub) break;
            }
        });
    }
 }
static Edges adjacent(const Mixer& m,const Tile& tile,Profiles& prof,Counts& c) {
    int d=prof.d,k=m.k;
    U wl=m.base(tile.own[0][0],d),wh=m.base(tile.own[1][0],d),lowmask=mask(k);
    std::array<std::vector<int>,2> ids;
    for(int s=0;s<2;s++){
        ids[s].assign(tile.N,-1);
        for(int j=0;j<tile.N;j++) {
            assert(m.base(tile.own[s][j],d)==(s?wh:wl));
            int mid=(m.base(tile.own[s][j],k)>>(m.n-d))&lowmask;
            assert(ids[s][mid]==-1);
            ids[s][mid]=j;
        }
    }
    Edges found;
    coarse(m,wl,wh,prof,c,[&](U i,U j){found.insert(ids[0][i]*tile.N+ids[1][j]);});
    return found;
}
// A pair of response classes turns the full deterministic phase into two unary keys.
static Edges carry_join(const Mixer& m,const Tile& tile,Counts& c) {
    int sbit=m.n-m.k;
    std::array<std::map<Pair,std::vector<int>>,2> groups;
    std::array<V,2> base;
    for(int s=0;s<2;s++) for(int i=0;i<tile.N;i++){
        U x=tile.own[s][i];
        groups[s][{(m.J*(x&mask(sbit))&m.word)>>sbit,x>>sbit}].push_back(i);
        base[s].push_back(m.v(x));
    }
    c.carry_groups+=groups[0].size()+groups[1].size();
    Edges out;
    using Item=std::pair<U,int>;
    for(auto& [lt,L]:groups[0]) for(auto& [ht,H]:groups[1]){
        c.carry_blocks++;
        int shift=std::bit_width(2*m.W);
        std::unordered_map<U,std::vector<Item>> bins;
        auto response=[&](int side,int id,int other){
            U value=m.v(tile.own[1-side][other]^tile.send[side][id]);
            return (base[side][id]-(value-base[1-side][other])-(side?m.G:0))&m.word;
        };
        for(int j:H){
            U key=response(1,j,L.front());
            bins[key>>shift].emplace_back(key,j);
        }
        for(auto& [id,list]:bins) if(list.size()>8){
            std::sort(list.begin(),list.end(),[&](Item a,Item b){
                c.carry_sort++;return a.first<b.first;
            });
        }
        c.carry_keys+=L.size()+H.size();
        for(int i:L){
            U x=response(0,i,H.front()),l=(x-m.W)&m.word,h=(x+m.W)&m.word;
            auto scan=[&](U bucket,U lo,U hi){
                c.carry_lookups++;
                auto it=bins.find(bucket);
                if(it==bins.end()) return;
                auto& list=it->second;
                if(list.size()<=8){
                    for(auto [key,j]:list){c.carry_comparisons++;if(key>=lo && key<=hi) out.insert(i*tile.N+j);}
                }else{
                    auto first=std::lower_bound(list.begin(),list.end(),lo,[&](Item a,U b){
                        c.carry_comparisons++;return a.first<b;
                    });
                    for(;first!=list.end();++first){
                        c.carry_comparisons++;
                        if(first->first>hi) break;
                        out.insert(i*tile.N+first->second);
                    }
                }
            };
            // The interval is shorter than the dyadic bin, including when it wraps.
            if((l>>shift)==(h>>shift)) scan(l>>shift,l,h);
            else {scan(l>>shift,l,m.word);scan(h>>shift,0,h);}
        }
    }
    c.carry_pairs+=out.size();
    return out;
}
struct Axis {U q;int s;U w;};
struct Key {
    std::array<U,4> x{};
    bool operator==(const Key&) const =default;
};
struct Hash {
    size_t operator()(const Key& v) const {
        U z=0x9e3779b97f4a7c15ULL;
        for(auto x:v.x){z^=x+0x9e3779b97f4a7c15ULL+(z<<6)+(z>>2);}
        return z;
    }
};
struct Record {U y,types;int id;};
struct JointGrid {
    const Mixer& m; Counts& c; int r;
    std::vector<Axis> axes;
    Profiles exact;
    std::array<std::unordered_map<U,std::vector<Key>>,2> templates;
    JointGrid(const Mixer& m,Counts& c,int r,std::vector<Axis> axes):
        m(m),c(c),r(r),axes(std::move(axes)),exact(m,c,r,r,0){}
    const std::vector<Key>& offsets(U types,const Key& fraction,bool query){
        U cachekey=types;
        for(size_t j=0;j<axes.size();j++) cachekey=(cachekey<<2)|fraction.x[j];
        auto [it,fresh]=templates[query].try_emplace(cachekey);
        if(!fresh) return it->second;
        c.grid_tables++;
        std::unordered_set<Key,Hash> unique;
        V sums(1,0);
        for(int i=0;i<r;i++){
            size_t count=sums.size();
            U w=m.weight(r,i,(types>>(2*i))&3);
            for(size_t j=0;j<count;j++) sums.push_back((sums[j]+w)&m.word);
        }
        for(U delta:sums){
            Key value;
            std::array<U,4> lo{},length{};
            for(size_t j=0;j<axes.size();j++){
                auto a=axes[j];int bits=std::min(2,a.s);
                U guard=U(1)<<(a.s-bits);
                U point=((fraction.x[j]*guard)+a.q*delta)&m.word;
                // Right uses a base rounded down by <guard. The error difference is <guard.
                U pad=query ? a.w+guard-1 : 0;
                U first=((point-pad)&m.word)>>a.s,last=((point+pad)&m.word)>>a.s;
                lo[j]=first;
                U bins=mask(m.n-a.s);
                if(static_cast<__uint128_t>(2)*pad+1 >= static_cast<__uint128_t>(m.word)+1)
                    length[j]=bins+1;
                else length[j]=1+((last-first)&bins);
                // An almost complete circular range can start and end in the same bin.
                if(length[j]==1 && static_cast<__uint128_t>(2)*pad >= (U(1)<<a.s))
                    length[j]=bins+1;
            }
            auto walk=[&](auto&& self,size_t j)->void{
                if(j>=axes.size() || j>=4){c.grid_steps++;unique.insert(value);return;}
                U bins=mask(m.n-axes[j].s);
                for(U i=0;i<length[j];i++){value.x[j]=(lo[j]+i)&bins;self(self,j+1);}
            };
            walk(walk,0);
        }
        it->second.assign(unique.begin(),unique.end());
        return it->second;
    }
    template<class Sink> void keys(const Record& v,bool query,Sink sink){
        Key base,frac;
        U phase=m.I*v.y-(query?0:m.G);
        for(size_t j=0;j<axes.size();j++){
            auto a=axes[j];U x=a.q*phase&m.word;
            base.x[j]=x>>a.s;
            int f=std::min(2,a.s);
            frac.x[j]=(x>>(a.s-f))&mask(f);
        }
        for(auto offset:offsets(v.types,frac,query)){
            for(size_t j=0;j<axes.size();j++)
                offset.x[j]=(offset.x[j]+base.x[j])&mask(m.n-axes[j].s);
            sink(offset);
        }
    }
    Edges report(const Tile& tile) {
        int f=m.k-r;
        std::array<std::vector<Record>,2> rec;
        for(int s=0;s<2;s++) for(int id=0;id<tile.N;id++){
            U w=m.base(tile.own[s][id],m.k);
            for(int prefix=0;prefix<(1<<f);prefix++){
                U y=undo(w|(U(prefix)<<(m.n-m.k)),m.b);
                rec[s].push_back({y,m.profile(y,r),id});c.records++;
            }
        }
        std::unordered_map<Key,std::vector<int>,Hash> postings;
        for(size_t i=0;i<rec[1].size();i++)
            keys(rec[1][i],false,[&](Key x){postings[x].push_back(i);c.inserted++;});
        Edges found;
        std::vector<int> seen(rec[1].size(),-1);
        U highY=undo(mask(r)<<(m.n-r),m.b);
        for(size_t i=0;i<rec[0].size();i++){
            auto l=rec[0][i];
            keys(l,true,[&](Key x){
                c.lookups++;
                auto it=postings.find(x);
                if(it==postings.end()) return;
                for(int j:it->second){
                    c.postings++;
                    if(seen[j]==int(i)) continue;
                    seen[j]=i;
                    auto h=rec[1][j];int edge=l.id*tile.N+h.id;
                    if(found.contains(edge)) continue;
                    c.candidates++;
                    U profile=shapes(l.types,h.types,0,r).key;
                    U center=m.G-m.I*(h.y-(l.y^highY));
                    c.probes++;
                    if(exact.visit(exact.table(profile),center,true,[](U){})) found.insert(edge);
                }
            });
        }
        return found;
    }
};
struct Point {U value,id;};
using WordLists=std::array<std::vector<Point>,2>;
template<class Emit> static void sweep_words(const Mixer& m,WordLists& sides,Counts& c,Emit emit){
    for(auto& words:sides){
        std::sort(words.begin(),words.end(),[](Point x,Point y){return x.value<y.value;});
        c.oracle_completions+=words.size();
    }
    auto& right=sides[1];
    size_t l=0,h=0;
    auto list=[&](U id,size_t a,size_t b) {
        for(size_t i=a;i<b;i++){emit(id,right[i].id);c.oracle_witnesses++;}
    };
    auto lower=[&](U x){return std::lower_bound(right.begin(),right.end(),x,
            [](Point a,U b){return a.value<b;})-right.begin();};
    auto upper=[&](U x){return std::upper_bound(right.begin(),right.end(),x,
            [](U a,Point b){return a<b.value;})-right.begin();};
    for(auto x:sides[0]){
        U lo=(x.value-m.W)&m.word,hi=(x.value+m.W)&m.word;
        if(lo>hi){list(x.id,0,upper(hi));list(x.id,lower(lo),right.size());continue;}
        while(l<right.size() && right[l].value<lo) l++;
        h=std::max(l,h);
        while(h<right.size() && right[h].value<=hi) h++;
        list(x.id,l,h);
    }
}
static Edges sweep(const Mixer& m,const Tile& tile,Counts& c) {
    WordLists sides;
    for(int s=0;s<2;s++){
        for(int i=0;i<tile.N;i++){
            U raw=tile.own[s][i]&mask(m.n-m.k);
            for(int j=0;j<tile.N;j++)
                sides[s].push_back({(m.v(raw|(U(j)<<(m.n-m.k)))-(s?m.G:0))&m.word,U(i)});
        }
    }
    Edges found;
    sweep_words(m,sides,c,[&](U i,U j){found.insert(i*tile.N+j);});
    return found;
}
static Pair raw_pair(std::istream& in){Pair x;in>>x[0]>>x[1];return x;}
static U syndrome(const std::vector<Pair>& rows,Pair x){
    U out=0;
    for(size_t i=0;i<rows.size();i++)
        out|=U((std::popcount(rows[i][0]&x[0]) ^ std::popcount(rows[i][1]&x[1]))&1)<<i;
    return out;
}
static V forward(const Mixer& m,const Chart& graph,Counts& c) {
    std::array<std::array<std::array<U,256>,8>,2> table{};
    for(int s=0;s<2;s++) for(int j=0;j<(m.n+7)/8;j++) for(int t=0;t<256;t++){
        Pair x{};x[s]=U(t)<<(8*j);table[s][j][t]=syndrome(graph.rows,x);
    }
    V ans;U target=syndrome(graph.rows,graph.base);
    for(U u=0;u<=m.word;u++){
        U l=m.mix(u),h=m.mix(u+m.G),v=0;
        for(int j=0;j<(m.n+7)/8;j++,l>>=8,h>>=8) v^=table[0][j][l&255]^table[1][j][h&255];
        if(v==target) ans.push_back(u);
    }
    c.oracle_seeds=m.word+1;
    return ans;
}
#include "rank.hpp"

int main(int argc,char** argv) {
    if(argc==2 && std::string_view(argv[1])=="rank") return rank_run(true);
    if(argc==2 && std::string_view(argv[1])=="solve") return rank_run(false);
    int n,k,r,whole,structured,t,num;
    U I,J,G;
    if(!(std::cin>>n>>k>>r>>I>>J>>G>>whole>>structured>>t>>num)) return 1;
    if(n<12 || n>64 || k<1 || 2*k>(27*n+32)/64 || k>12 || t<0 || t>2*k || t>16 || 2*k-t>16 || num>4) return 2;
    Mixer m(n,k,I,J,G);
    std::vector<Axis> axes(num);
    for(auto& a:axes) std::cin>>a.q>>a.s>>a.w;
    Chart graph;graph.base=raw_pair(std::cin);
    for(auto [v,count]:{std::pair{&graph.p,k},{&graph.q,k},{&graph.z,n-2*k},{&graph.rows,n}})
        for(int i=0;i<count;i++) v->push_back(raw_pair(std::cin));
    if(!std::cin) return 3;
    for(const auto* basis:{&graph.p,&graph.q,&graph.z})
        for(Pair x:*basis) if(syndrome(graph.rows,x)) throw std::runtime_error("invalid graph basis");
    auto p=Chart::span(graph.p),q=Chart::span(graph.q);
    Counts c; JointGrid grid(m,c,r,axes);
    Profiles prof(m,c,2*k,t,k);
    V all_seeds;
    auto outer=whole?Chart::span(graph.z):std::vector<Pair>(1);
    for(Pair z:outer){
        Pair base{z[0]^graph.base[0],z[1]^graph.base[1]};
        auto before=Clock::now();
        Tile tile(m,p,q,base);
        Edges found=structured?adjacent(m,tile,prof,c):grid.report(tile);
        Edges det;V seeds;std::vector<int> deg(2*tile.N);
        for(int id:found){
            int i=id/tile.N,j=id%tile.N;
            deg[i]++;deg[tile.N+j]++;
            auto x=tile.actual(i,j);
            U vl=m.v(x[0]);
            if(m.circ(m.v(x[1])-vl-m.G)>m.W) continue;
            det.insert(id);
            U u=undo(vl,m.a);
            if(m.mix(u+m.G)==x[1]) seeds.push_back(u);
        }
        c.reporter_seconds+=std::chrono::duration<double>(Clock::now()-before).count();
        before=Clock::now();
        if(found!=sweep(m,tile,c)) throw std::runtime_error("existential pair set");
        // For whole runs compare every tile's deterministic pair set by a separate inverse walk.
        Edges direct;V planted;
        for(int i=0;i<tile.N;i++) for(int j=0;j<tile.N;j++){
            auto x=tile.actual(i,j);
            U vh=m.v(x[1]),vl=m.v(x[0]);
            if(m.circ(vh-vl-m.G)<=m.W) direct.insert(i*tile.N+j);
            U u=(undo(vh,m.a)-m.G)&m.word;
            if(m.mix(u)==x[0]) planted.push_back(u);
        }
        std::sort(seeds.begin(),seeds.end());std::sort(planted.begin(),planted.end());
        if(structured==2 && carry_join(m,tile,c)!=direct) throw std::runtime_error("carry join");
        if(det!=direct || seeds!=planted) throw std::runtime_error("direct chart comparison");
        c.oracle_chart_pairs+=U(tile.N)*tile.N;
        all_seeds.insert(all_seeds.end(),seeds.begin(),seeds.end());
        c.max_degree=std::max<U>(c.max_degree,*std::max_element(deg.begin(),deg.end()));
        c.ex+=found.size();c.det+=det.size();c.seeds+=seeds.size();c.tiles++;
        c.oracle_seconds+=std::chrono::duration<double>(Clock::now()-before).count();
    }
    if(whole){
        auto before=Clock::now();
        auto words=forward(m,graph,c);
        std::sort(all_seeds.begin(),all_seeds.end());
        if(words!=all_seeds) throw std::runtime_error("full forward seed set");
        c.oracle_seconds+=std::chrono::duration<double>(Clock::now()-before).count();
    }
    std::cout<<"{";
#define FIELD(x) std::cout << "\"" #x "\":" << c.x << ","
    FIELD(tiles);FIELD(tables);FIELD(table_terms);FIELD(table_comparisons);FIELD(partial_terms);
    FIELD(probe_build_comparisons);FIELD(sort_equal_checks);FIELD(probes);FIELD(search_comparisons);
    FIELD(directory_rows);FIELD(directory_bins);FIELD(directory_queries);FIELD(normalized_hits);FIELD(representatives);FIELD(records);FIELD(grid_tables);FIELD(grid_steps);
    FIELD(inserted);FIELD(lookups);FIELD(postings);FIELD(candidates);FIELD(ex);FIELD(det);FIELD(seeds);
    FIELD(max_degree);FIELD(oracle_completions);FIELD(oracle_witnesses);FIELD(oracle_chart_pairs);
    FIELD(oracle_seeds);FIELD(reporter_seconds);
    if(structured==2){FIELD(carry_groups);FIELD(carry_blocks);FIELD(carry_keys);FIELD(carry_sort);FIELD(carry_lookups);
        FIELD(carry_comparisons);FIELD(carry_pairs);}
    std::cout<<"\"oracle_seconds\":"<<c.oracle_seconds<<"}\n";
}
