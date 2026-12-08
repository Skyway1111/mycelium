#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using U = std::uint64_t;
using Big = __int128_t;
using Bytes = std::vector<unsigned char>;
U mask(int n) { return n == 64 ? ~U(0) : (U(1) << n) - 1; }
U inverse(U x) { U y = x; for (int i=0;i<6;++i) y *= 2-x*y; return y; }
U circle(U x, U m) { return std::min(x&m, -x&m); }

struct Word {
    int n, a, b;
    U m, i, j, g, w;
    Word(int bits,U first,U second,U stride):n(bits),a((30*n+32)/64),b((27*n+32)/64),m(mask(n)),i(first),j(second),g(stride),w(2*mask(n-a)) {}
    U undo(U x,int s) const { for (int d=s;d<n;d*=2) x ^= x>>d; return x&m; }
    U v(U x) const { return i*undo((x*j)&m,b)&m; }
    U seed(U x) const { return undo(v(x),a); }
    U mix(U x) const { x&=m; x=inverse(i)*(x^(x>>a))&m; return inverse(j)*(x^(x>>b))&m; }
};

struct Chart {
    const Word& w;
    int k, N, low;
    std::array<U,2> base;
    std::array<std::vector<U>,2> axes, cross;
    Chart(const Word& model,int bits):w(model),k(bits),N(1<<k),low(w.n-k) {
        for (int side=0;side<2;++side) {
            std::cin>>base[side]; axes[side]={0}; cross[side]={0};
            for (int i=0;i<k;++i) {
                U own,opp; std::cin>>own>>opp;
                int n=axes[side].size();
                for(int j=0;j<n;++j) { axes[side].push_back(axes[side][j]^own); cross[side].push_back(cross[side][j]^opp); }
            }
        }
    }
    U raw(int side,int own,int other,U outer=0) const {
        return base[side]^(outer<<k)^axes[side][own]^(cross[side][other]<<low);
    }
};

using Record=std::pair<U,int>;
Bytes sweep(const Word& w,int k,const std::array<std::vector<U>,2>& words) {
    int N=1<<k,d=w.n-k;
    std::array<std::vector<Record>,2> pts;
    for(int s=0;s<2;++s) {
        auto& a=pts[s]; a.reserve(words[s].size()*N);
        for(std::size_t id=0;id<words[s].size();++id) for(int top=0;top<N;++top)
            a.emplace_back((w.v((words[s][id]&mask(d))|(U(top)<<d))-s*w.g)&w.m,int(id));
        std::sort(a.begin(),a.end());
    }
    Bytes edges(words[0].size()*words[1].size());
    Big P=Big(1)<<w.n;
    for(Big offset:{-P,Big(0),P}) {
        std::size_t lo=0,hi=0;
        for(auto [x,i]:pts[0]) {
            Big center=x+offset;
            while(lo<pts[1].size() && pts[1][lo].first<center-w.w) ++lo;
            hi=std::max(hi,lo);
            while(hi<pts[1].size() && pts[1][hi].first<=center+w.w) ++hi;
            for(auto j=lo;j<hi;++j) edges[i*words[1].size()+pts[1][j].second]=1;
        }
    }
    return edges;
}

// Each entry maps a subset of incoming borrow triples to the reachable next subset.
using Table=std::array<std::array<std::array<std::array<unsigned char,256>,8>,16>,2>;
Table transitions() {
    Table tab{};
    for(int active=0;active<2;++active) for(int masks=0;masks<16;++masks) for(int diff=0;diff<8;++diff) {
        auto& row=tab[active][masks][diff];
        for(int s=0;s<8;++s) for(int l=0;l<2;++l) {
            int h=l^(s&1)^(diff&1), t=h-l-(s&1);
            int x=(h^((masks>>1)&1))-(l^(masks&1))-((s>>1)&1);
            int y=active ? (h^((masks>>3)&1))-(l^((masks>>2)&1))-(s>>2) : 0;
            if(((x&1)!=((diff>>1)&1)) || (active && ((y&1)!=(diff>>2)))) continue;
            row[1<<s]|=1<<((t<0)+2*(x<0)+4*(y<0));
        }
        for(int t=1;t<256;++t) row[t]|=row[t&(t-1)]|row[t&-t];
    }
    return tab;
}
const Table dfa=transitions();

struct Point { U base; int id, a, b; std::array<U,4> phase{}; U group; };
struct Shift { U residue; int x,y; bool operator<(const Shift& rhs) const {return residue<rhs.residue;} };
struct Axis { U q, radius; int bits; };
struct Key { std::array<U,5> v{}; bool operator==(const Key&) const = default; };
struct Hash { std::size_t operator()(const Key& k) const { U h=0; for(U x:k.v) h=(h^(x+0x9e3779b97f4a7c15ull+(h<<6)+(h>>2))); return h; } };
struct Tally { U anchors=0,bins=0,postings=0,filtered=0,aliases=0,steps=0,edges=0,exact=0,seeds=0; };

struct Join {
    const Word& w;
    int k,s,r,h,c,d,s1,s2;
    U m, digit, carryMask, clear;
    std::vector<Axis> axes;
    std::vector<Shift> shifts;
    Join(const Word& word,int cut,int split):w(word),k(cut),s(split),r(k-s),h(std::min(r,w.n-2*w.b)),c(r-h),d(w.n-r),s1(d-w.b),s2(std::max(0,d-2*w.b)),m(mask(d)),digit(mask(r)),carryMask(mask(h)),clear(m&~(digit<<s1)&~(carryMask<<s2)) {
        if(w.w>=((m+1)>>1)) throw std::runtime_error("audit requires W < half the low modulus");
        int count; std::cin>>count;
        for(int z=0;z<count;++z) { U q,R; std::cin>>q>>R; if(R<((m+1)>>1)) axes.push_back({q,R,int(std::bit_width(R))}); }
        if(axes.size()>4) throw std::runtime_error("too many axes");
        for(int x=-int(digit);x<=int(digit);++x) for(int y=-int(carryMask);y<=int(carryMask);++y)
            shifts.push_back({(w.i*((U(x)<<s1)+(U(y)<<s2)))&m,x,y});
        std::sort(shifts.begin(),shifts.end());
    }
    Point point(int side,U raw,int id,U group) const {
        U y=w.undo(raw*w.j&m,w.b),base=(w.i*(y&clear)-side*w.g)&w.m;
        Point p{base,id,int((y>>s1)&digit),int((y>>s2)&carryMask),{},group};
        for(std::size_t j=0;j<axes.size();++j) p.phase[j]=axes[j].q*base&m;
        return p;
    }
    bool borrow(const Point& l,const Point& z,int dt,int dx,int dy,Tally& cost) const {
        unsigned state=1;
        for(int j=0;j<r && state;++j) {
            ++cost.steps;
            bool active=j>=c; int t=std::max(0,j-c);
            int tags=((l.a>>j)&1)|(((z.a>>j)&1)<<1)|(((l.b>>t)&1)<<2)|(((z.b>>t)&1)<<3);
            int bits=((dt>>j)&1)|(((U(dx)>>j)&1)<<1)|(((U(dy)>>t)&1)<<2);
            state=dfa[active][tags][bits][state];
        }
        return state & (3u<<(2*(dx<0)+4*(dy<0)));
    }
    bool compatible(const Point& l,const Point& z,Tally& cost) const {
        U base=z.base-l.base, lo=(-base-w.w)&m, hi=(-base+w.w)&m;
        auto range=[&](U low,U high){
            auto it=std::lower_bound(shifts.begin(),shifts.end(),Shift{low,0,0});
            for(;it!=shifts.end() && it->residue<=high;++it) {
                ++cost.aliases;
                U raw=base+w.i*((U(it->x)<<s1)+(U(it->y)<<s2));
                U noise=raw&m; if(noise>w.w) noise|=~m;
                int dt=(((noise-raw)>>d)*inverse(w.i))&digit;
                if(borrow(l,z,dt,it->x,it->y,cost)) return true;
            }
            return false;
        };
        return lo<=hi ? range(lo,hi) : range(lo,m)||range(0,hi);
    }
    std::unordered_set<U> run(const Chart& chart,U outer,bool deterministic,Tally& cost,std::vector<U>* solutions=nullptr) const {
        int N=chart.N,S=1<<s;
        std::unordered_set<U> out;
        std::unordered_map<Key,std::vector<Point>,Hash> bins;
        auto emit=[&](int side,auto visit) {
            for(int i=0;i<N;++i) for(int j=0;j<S;++j) {
                U raw=chart.raw(side,i,0,outer)^(U(j)<<chart.low);
                // j is the opposite top contribution in x, before multiplication by J.
                U ownTag=chart.cross[1-side][i]&mask(s);
                U group=!deterministic ? 0 : (side ? (U(j)<<s)|ownTag : (ownTag<<s)|j);
                ++cost.anchors; visit(point(side,raw,i,group));
            }
        };
        emit(1,[&](const Point& p){ Key key; key.v[4]=p.group; for(std::size_t j=0;j<axes.size();++j) key.v[j]=p.phase[j]>>axes[j].bits; bins[key].push_back(p); });
        emit(0,[&](const Point& p){
            Key key; key.v[4]=p.group;
            auto walk=[&](auto&& self,std::size_t j)->void {
                if(j<axes.size()) {
                    auto [q,R,shift]=axes[j]; (void)q;
                    U binsMask=m>>shift, start=(p.phase[j]-R)&m;
                    U count=std::min(binsMask+1,1+(((start&mask(shift))+2*R)>>shift));
                    for(U t=0;t<count;++t) { key.v[j]=((start>>shift)+t)&binsMask; self(self,j+1); }
                    return;
                }
                ++cost.bins; auto it=bins.find(key); if(it==bins.end()) return;
                for(const Point& z:it->second) {
                    ++cost.postings; bool good=true;
                    for(std::size_t a=0;a<axes.size();++a) if(circle(p.phase[a]-z.phase[a],m)>axes[a].radius) {good=false;break;}
                    if(!good) continue;
                    ++cost.filtered; U edge=U(p.id)*N+z.id;
                    if(out.contains(edge) || (!deterministic && !compatible(p,z,cost))) continue;
                    U xl=chart.raw(0,p.id,z.id,outer),xh=chart.raw(1,z.id,p.id,outer);
                    bool exact=circle(w.v(xh)-w.v(xl)-w.g,w.m)<=w.w;
                    if(deterministic && !exact) continue;
                    out.insert(edge); ++cost.edges;
                    if(exact) { ++cost.exact; U u=w.seed(xl); if(w.mix(u+w.g)==xh) {++cost.seeds; if(solutions) solutions->push_back(u);} }
                }
            }; walk(walk,0);
        }); return out;
    }
};

void print(const Tally& a) {
    std::cout<<"{\"anchor_records\":"<<a.anchors<<",\"bin_probes\":"<<a.bins<<",\"postings\":"<<a.postings<<",\"coarse_hits\":"<<a.filtered<<",\"aliases_tested\":"<<a.aliases<<",\"borrow_steps\":"<<a.steps<<",\"edges\":"<<a.edges<<",\"deterministic\":"<<a.exact<<",\"seeds\":"<<a.seeds<<"}";
}
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    int n,k; U I,J,G; std::cin>>n>>k>>I>>J>>G; if(!std::cin) return 2;
    Word w(n,I,J,G); std::string mode=argv[1];
    if(mode=="oracle") {
        std::array<std::vector<U>,2> words;
        for(auto& side:words) { int count; std::cin>>count; side.resize(count); for(auto& x:side) std::cin>>x; }
        auto edges=sweep(w,k,words); std::cout.write(reinterpret_cast<const char*>(edges.data()),edges.size()); return 0;
    }
    Chart chart(w,k); int splits; std::cin>>splits;
    std::array<std::vector<U>,2> words;
    for(int side:{0,1}) for(int i=0;i<chart.N;++i) words[side].push_back(chart.raw(side,i,0));
    std::vector<U> referenceSeeds; Bytes all=sweep(w,k,words),det(chart.N*chart.N);
    for(int i=0;i<chart.N;++i) for(int j=0;j<chart.N;++j) det[i*chart.N+j]=circle(w.v(chart.raw(1,j,i))-w.v(chart.raw(0,i,j))-G,w.m)<=w.w;
    if(mode=="solve") {
        if(n>24) return 2;
        std::vector<int> rev(chart.N); for(int q=0;q<chart.N;++q) rev[chart.cross[0][q]]=q;
        for(U u=0;u<=w.m;++u) {
            U x=w.mix(u)^chart.base[0]; int p=x&mask(k); x^=chart.axes[0][p];
            int q=rev[x>>chart.low]; U outer=(x&mask(chart.low))>>k;
            if(w.mix(u+G)==chart.raw(1,q,p,outer)) referenceSeeds.push_back(u);
        }
    }
    for(int idx=0;idx<splits;++idx) {
        int split; std::cin>>split; Join join(w,k,split);
        std::cout<<"{\"split\":"<<split<<",\"shared_displacements\":"<<join.shifts.size()<<",\"full\":";
        for(int group=0;group<2;++group) {
            Tally t; auto result=join.run(chart,0,group,t); const auto& expected=group?det:all;
            if(result.size()!=std::size_t(std::count(expected.begin(),expected.end(),1)) || !std::all_of(result.begin(),result.end(),[&](U edge){return expected[edge];})) throw std::runtime_error("tile mismatch");
            if(group) std::cout<<",\"chart\":";
            print(t);
        }
        if(mode=="solve") {
            Tally t; std::vector<U> solutions; U tiles=U(1)<<(n-2*k);
            for(U outer=0;outer<tiles;++outer) join.run(chart,outer,true,t,&solutions);
            std::sort(solutions.begin(),solutions.end()); if(solutions!=referenceSeeds) throw std::runtime_error("forward mismatch");
            std::cout<<",\"tiles\":"<<tiles<<",\"global\":"; print(t);
        }
        std::cout<<"}\n";
    }
    if(!std::cin) throw std::runtime_error("short input");
}
