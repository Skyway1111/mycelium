// Fixed-offset suffix-table query inside primal cells, followed by the signed borrow test.
#include "../xsetseed_astra_w2_invgraph/common.hpp"
#include <cmath>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <unordered_set>

using S=long long;
struct Label {S q,x,y,a,b,p0; U raw;};
struct Shift {S q,x,y,p0;};
struct Cell {
    S x,y,z;
    bool operator==(const Cell&) const=default;
};
struct CellHash {
    size_t operator()(const Cell& p) const{return (U(p.x)*K1^U(p.y)*K2^U(p.z)*G);}
};
S floor_div(S a,S b) {S q=a/b; return q-(a%b<0);}

struct Step {
    std::array<U,64> pred{},succ{};
    U all=0;
    U pre(U mask) const {
        if(mask==~U(0)) return all;
        U out=0; while(mask){int i=std::countr_zero(mask);mask&=mask-1;out|=pred[i];}
        return out;
    }
    U post(U mask) const {
        U out=0; while(mask){int i=std::countr_zero(mask);mask&=mask-1;out|=succ[i];}
        return out;
    }
};
Step move_table[2][32][32];
int next_branch(int s,int a,int z,bool active) {
    int top=z+(a&1)+(s&1), t=top&1;
    int x=((a>>1)&1)+(t^((a>>3)&1))+((s>>1)&1);
    int y=active ? ((a>>2)&1)+(t^(a>>4))+(s>>2) : 0;
    return ((top>>1)|((x>>1)<<1)|((y>>1)<<2)) | ((x&1)<<3) | ((y&1)<<4);
}
void prepare() {
    for(int active:{0,1}) for(int a=0;a<32;++a) for(int b=0;b<32;++b) {
        auto& tab=move_table[active][a][b];
        for(int state=0;state<64;++state) for(int z:{0,1}) {
            int l=next_branch(state&7,a,z,active),r=next_branch(state>>3,b,z,active);
            if((l^r)&24) continue;
            int end=(l&7)|((r&7)<<3);
            tab.succ[state] |= U(1)<<end; tab.pred[end] |= U(1)<<state; tab.all |= U(1)<<state;
        }
    }
}

unsigned code(const Label& l,int f,int c) {
    unsigned out=0;
    for(int j=0;j<f;++j) {
        auto bit=[](S a,int n){return unsigned((U(a)>>n)&1);};
        unsigned x=bit(l.q,j)|bit(l.x,j)<<1|bit(l.a,j)<<3;
        if(j>=c) x |= bit(l.y,j-c)<<2|bit(l.b,j-c)<<4;
        out |= x<<(5*j);
    }
    return out;
}

struct Node {
    std::vector<std::pair<unsigned,int>> children;
    std::unordered_map<unsigned,U> viable;
    std::vector<int> ids;
};
struct Trie {
    int f,c;
    U entries=0;
    std::vector<Node> tree{1};
    Trie(int bits,int clipped):f(bits),c(clipped){}
    void add(unsigned word,int id) {
        int at=0;
        for(int j=0;j<f;++j,word>>=5) {
            int found=-1;
            for(auto [a,t]:tree[at].children) if(a==(word&31)) {found=t;break;}
            if(found<0) {
                found=tree.size();tree[at].children.emplace_back(word&31,found);tree.emplace_back();
            }
            at=found;
        }
        tree[at].ids.push_back(id);
    }
    U suffix(int node,int j,unsigned word) {
        if(j==f) return ~U(0);
        auto& memo=tree[node].viable;
        auto it=memo.find(word); if(it!=memo.end()) return it->second;
        U out=0;
        for(auto [a,t]:tree[node].children) {
            out |= move_table[j>=c][word&31][a].pre(suffix(t,j+1,word>>5));
            if(out==~U(0)) break;
        }
        memo.emplace(word,out);++entries;return out;
    }
    template<class Emit> void search(int node,int j,unsigned word,U reached,Emit& emit) {
        if(!(reached&suffix(node,j,word))) return;
        if(j==f) {for(int id:tree[node].ids) emit(id);return;}
        for(auto [a,t]:tree[node].children) {
            U state=move_table[j>=c][word&31][a].post(reached);
            if(state) search(t,j+1,word>>5,state,emit);
        }
    }
};

using BorrowTable=std::array<std::array<std::array<std::array<unsigned char,256>,8>,16>,2>;
BorrowTable make_borrows() {
    BorrowTable tab{};
    for(int act:{0,1}) for(int masks=0;masks<16;++masks) for(int d=0;d<8;++d) {
        auto& row=tab[act][masks][d];
        for(int s=0;s<8;++s) for(int l:{0,1}) {
            int h=(l^s^d)&1, t=h-l-(s&1), x=(h^((masks>>1)&1))-(l^(masks&1))-((s>>1)&1);
            int y=act ? (h^((masks>>3)&1))-(l^((masks>>2)&1))-(s>>2) : 0;
            if((x&1)!=((d>>1)&1) || (act && ((y&1)!=(d>>2)))) continue;
            row[1<<s] |= 1<<((t<0)|((x<0)<<1)|((y<0)<<2));
        }
        for(int i=1;i<256;++i) row[i] |= row[i&-i]|row[i&(i-1)];
    }
    return tab;
}
const auto borrows=make_borrows();
bool exact(const Label& l,const Label& r,S dx,S dy,int k,int c) {
    U dt=r.q-l.q;
    int state=1;
    for(int i=0;i<k && state;++i) {
        int j=std::max(0,i-c);
        int m=((l.a>>i)&1)|(((r.a>>i)&1)<<1)|(((l.b>>j)&1)<<2)|(((r.b>>j)&1)<<3);
        int d=((dt>>i)&1)|(((U(dx)>>i)&1)<<1)|(((U(dy)>>j)&1)<<2);
        state=borrows[i>=c][m][d][state];
    }
    return state & (3<<(2*(dx<0)+4*(dy<0)));
}

struct Group {std::vector<int> rows;std::unique_ptr<Trie> trie;};
using Edges=std::unordered_set<U>;
Edges sweep(const std::vector<Label>& L,const std::vector<Label>& R,const Model& m,int k,U I,U J,U G,U W) {
    using Point=std::pair<U,int>;
    std::vector<Point> pts[2];
    for(int s:{0,1}) {
        const auto& labels=s?R:L;
        for(int i=0;i<int(labels.size());++i) for(int t=0;t<(1<<k);++t) {
            U x=(labels[i].raw&mask(m.n-k))|(U(t)<<(m.n-k));
            U y=(I*m.unshift(J*x&m.m,m.b)-s*G)&m.m;
            pts[s].emplace_back(y,i);
        }
        std::sort(pts[s].begin(),pts[s].end());
    }
    Edges out;
    using Big=__int128_t;
    for(int delta:{-1,0,1}) {
        size_t lo=0,hi=0;
        for(auto [x,i]:pts[0]) {
            Big center=Big(x)+delta*(Big(1)<<m.n);
            while(lo<pts[1].size() && pts[1][lo].first<center-W) ++lo;
            hi=std::max(lo,hi);
            while(hi<pts[1].size() && pts[1][hi].first<=center+W) ++hi;
            for(size_t j=lo;j<hi;++j) out.insert(U(i)*R.size()+pts[1][j].second);
        }
    }
    return out;
}

int main() {
    int n,k,c,f,num; U I,J,G; S W;
    if(!(std::cin>>n>>k>>c>>f>>I>>J>>G>>W>>num)) return 2;
    std::vector<Shift> shifts(num);
    for(auto& v:shifts) std::cin>>v.q>>v.x>>v.y>>v.p0;
    std::vector<Label> L,R;
    for(auto side:{&L,&R}) {
        int len;std::cin>>len;side->resize(len);
        for(auto& l:*side) std::cin>>l.q>>l.x>>l.y>>l.a>>l.b>>l.p0>>l.raw;
    }
    if(!std::cin) return 2;
    prepare(); S N=S(1)<<k, H=N>>c;
    auto cell=[&](const Label& p){return Cell{floor_div(p.x,N),floor_div(p.y,H),floor_div(p.p0,W+1)};};
    std::unordered_map<Cell,Group,CellHash> buckets;
    for(int j=0;j<int(R.size());++j) buckets[cell(R[j])].rows.push_back(j);
    for(auto& [pos,g]:buckets) if(g.rows.size()>8) {
        g.trie=std::make_unique<Trie>(f,c);
        for(int j:g.rows) g.trie->add(code(R[j],f,c),j);
    }
    Edges out; U visited=0, group_hits=0, proposed=0, boxes=0;
    for(auto v:shifts) for(int i=0;i<int(L.size());++i) {
        auto l=L[i];l.q-=v.q;l.x-=v.x;l.y-=v.y;l.p0-=v.p0;
        auto center=cell(l); ++visited; unsigned key=code(l,f,c);
        for(S x=center.x-1;x<=center.x+1;++x) for(S y=center.y-1;y<=center.y+1;++y)
            for(S z=center.z-1;z<=center.z+1;++z) {
                auto it=buckets.find({x,y,z});if(it==buckets.end()) continue;
                ++group_hits;
                auto emit=[&](int j) {
                    ++proposed; const auto& r=R[j];
                    S dx=l.x-r.x,dy=l.y-r.y;
                    if(std::abs(dx)>=N || std::abs(dy)>=H || std::abs(l.p0-r.p0)>W) return;
                    ++boxes; U id=U(i)*R.size()+j;
                    if(!out.contains(id) && exact(l,r,dx,dy,k,c)) out.insert(id);
                };
                auto& group=it->second;
                if(group.trie) group.trie->search(0,0,key,1,emit);
                else for(int j:group.rows) emit(j);
            }
    }
    U entries=0;for(auto& [_,g]:buckets) if(g.trie) entries+=g.trie->entries;
    if(out!=sweep(L,R,Model(n),k,I,J,G,W)) throw std::runtime_error("all-alias word-sweep mismatch");
    std::cout<<"{\"offsets\":"<<num<<",\"left_offset_queries\":"<<visited<<",\"cell_queries\":"<<group_hits
      <<",\"suffix_entries\":"<<entries<<",\"proposals\":"<<proposed<<",\"in_box\":"<<boxes
      <<",\"existential\":"<<out.size()<<",\"pairs\":"<<L.size()*R.size()<<"}\n";
}
