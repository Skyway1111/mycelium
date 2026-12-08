// Exact input-dependent subdivision of circles of physical completions.
#include "../xsetseed_astra_w2_invgraph/common.hpp"
#include <iostream>
#include <map>
#include <set>
#include <string>

struct Anchor {
    const std::vector<U>* shape;
    U shift;
};

struct Catalog {
    Model model;
    int k, cut;
    U first, second, stride, radius, variable;
    std::map<U,std::vector<U>> shapes;

    Catalog(int n,int bits,U k1,U k2,U g) :
        model(n),k(bits),cut(n-bits),first(inv(k1)),second(inv(k2)),
        stride(g),radius(2*mask(n-model.a)),variable(0) {
        U top=mask(k)<<cut;
        for(int j=0;j<n;j+=model.b) variable |= top>>j;
    }
    Anchor anchor(U x,bool high) {
        U raw=x*second & mask(cut);
        U zero=model.unshift(raw,model.b);
        U key=zero & variable;
        auto [it,fresh]=shapes.try_emplace(key);
        if(fresh) {
            auto& values=it->second;
            for(U t=0;t<=mask(k);++t)
                values.push_back(first*(key ^ model.unshift(t<<cut,model.b)) & model.m);
            std::sort(values.begin(),values.end());
        }
        return {&it->second,(first*(zero & ~variable)-(high?stride:0)) & model.m};
    }
    U literal(U x,U t,bool high) const {
        U raw=(x*second & mask(cut)) | (t<<cut);
        return (first*model.unshift(raw,model.b)-(high?stride:0)) & model.m;
    }
    bool close(U x,U y) const {
        return std::min((x-y)&model.m,(y-x)&model.m)<=radius;
    }
};

using Edge=std::pair<int,int>;
using Edges=std::set<Edge>;
struct Stats {U nodes=0, records=0, tests=0;};

// A cyclic shift of an already-sorted immutable shape in increasing word order.
struct Slice {
    const std::vector<U>* shape;
    U shift;
    int start, lo, hi, id;
    U value(int j,U mask) const {
        return ((*shape)[(start+j)&(int(shape->size())-1)]+shift) & mask;
    }
    int split(U middle,U mask) const {
        int l=lo, r=hi;
        while(l<r) {
            int m=l+(r-l)/2;
            if(value(m,mask)<middle) l=m+1;
            else r=m;
        }
        return l;
    }
};

struct Reporter {
    const Catalog& cat;
    Stats stats;
    Edges edges;
    const int bin_bits;
    Reporter(const Catalog& c):cat(c),bin_bits(std::bit_width(c.radius)) {}
    std::array<std::vector<Slice>,2> partition(const std::vector<Slice>& side,U middle) {
        std::array<std::vector<Slice>,2> out;
        for(auto r:side) {
            int m=r.split(middle,cat.model.m);
            if(r.lo<m) { auto s=r; s.hi=m; out[0].push_back(s); }
            if(m<r.hi) { r.lo=m; out[1].push_back(r); }
        }
        return out;
    }
    void visit(const std::vector<Slice>& left,const std::vector<Slice>& right,
               U base,int bits,U adjustment) {
        if(left.empty() || right.empty()) return;
        ++stats.nodes;
        stats.records+=left.size()+right.size();
        auto volume=[](const auto& side) {
            U sum=0; for(const auto& r:side) sum+=r.hi-r.lo; return sum;
        };
        if(bits<=bin_bits || volume(left)*volume(right)<=32) {
            for(const Slice& l:left) for(const Slice& r:right) {
                bool ok=false;
                for(int i=l.lo;i<l.hi && !ok;++i) {
                    U x=l.value(i,cat.model.m)-adjustment;
                    for(int j=r.lo;j<r.hi;++j) {
                        ++stats.tests;
                        if(cat.close(x,r.value(j,cat.model.m))) { ok=true; break; }
                    }
                }
                if(ok) edges.emplace(l.id,r.id);
            }
            return;
        }
        U mid=base+(1ull<<(bits-1));
        auto l=partition(left,mid), r=partition(right,mid);
        visit(l[0],r[0],base,bits-1,adjustment);
        visit(l[1],r[1],mid,bits-1,adjustment);
    }
    void run(const std::vector<Anchor>& left,const std::vector<Anchor>& right) {
        auto roots=[&](const std::vector<Anchor>& side,U shift) {
            std::vector<Slice> out;
            for(size_t i=0;i<side.size();++i) {
                const auto& a=side[i];
                U offset=(a.shift+shift)&cat.model.m;
                auto first=std::lower_bound(a.shape->begin(),a.shape->end(),-offset & cat.model.m);
                out.push_back({a.shape,offset,int(first-a.shape->begin()),0,int(a.shape->size()),int(i)});
            }
            return out;
        };
        auto r=roots(right,0);
        U bin=1ull<<bin_bits;
        for(U adjustment:{0ull,bin,-bin}) visit(roots(left,adjustment),r,0,cat.model.n,adjustment);
    }
};

// Independent sorted sweep. Generate each completion from the original x word.
Edges reference(const Catalog& c,const std::vector<U>& left,const std::vector<U>& right) {
    std::array<std::vector<std::pair<U,int>>,2> pts;
    for(int side:{0,1}) {
        const auto& words=side?right:left;
        for(size_t i=0;i<words.size();++i) for(U t=0;t<=mask(c.k);++t)
            pts[side].emplace_back(c.literal(words[i],t,side),i);
        std::sort(pts[side].begin(),pts[side].end());
    }
    Edges output;
    // Three monotone translated sweeps also cover the wrap boundary.
    using Big=__int128_t;
    Big order=Big(1)<<c.model.n;
    for(Big delta:{-order,Big(0),order}) {
        size_t lo=0,hi=0;
        for(auto [x,id]:pts[0]) {
            Big center=Big(x)+delta;
            while(lo<pts[1].size() && pts[1][lo].first<center-c.radius) ++lo;
            hi=std::max(hi,lo);
            while(hi<pts[1].size() && pts[1][hi].first<=center+c.radius) ++hi;
            for(size_t j=lo;j<hi;++j) output.emplace(id,pts[1][j].second);
        }
    }
    return output;
}

void native() {
    int k;
    while(std::cin>>k) {
        if(k<9 || k>11) throw std::runtime_error("native audit expects k=9..11");
        Catalog c(64,k,K1,K2,G);
        std::vector<U> inputs[2][2];
        for(int side:{0,1}) for(int i=0;i<(1<<k);++i) {
            U w; int selected;
            if(!(std::cin>>w>>selected)) throw std::runtime_error("missing physical anchor");
            inputs[0][side].push_back(w);
            if(selected) inputs[1][side].push_back(w);
        }
        for(int subset:{0,1}) {
            auto &raw=inputs[subset];
            if(subset && raw[0]==inputs[0][0] && raw[1]==inputs[0][1]) continue;
            Reporter run(c);
            std::vector<Anchor> lists[2];
            for(int s:{0,1}) for(U x:raw[s]) lists[s].push_back(c.anchor(x,s));
            run.run(lists[0],lists[1]);
            if(run.edges!=reference(c,raw[0],raw[1])) throw std::runtime_error("native pair mismatch");
            std::cout<<"{\"n\":64,\"k\":"<<k<<",\"subset\":"<<subset
                     <<",\"left\":"<<raw[0].size()<<",\"right\":"<<raw[1].size()
                     <<",\"cumulative_shapes\":"<<c.shapes.size()<<",\"nodes\":"<<run.stats.nodes
                     <<",\"records\":"<<run.stats.records<<",\"tests\":"<<run.stats.tests
                     <<",\"pairs\":"<<run.edges.size()<<"}"<<std::endl;
        }
    }
}

void denominator() {
    int k, candidates;
    U stride, entries, count;
    const U inv1=31489458901606399ull, k2=1+(1ull<<63);
    while(std::cin>>k>>stride>>candidates>>entries>>count) {
        if(k<9 || k>11) throw std::runtime_error("unsupported denominator cut");
        Catalog c(64,k,inv(inv1),k2,stride);
        std::vector<U> raw;
        for(U a=0;a<=mask(k);++a) {
            U y=a<<(37-k);
            raw.push_back(k2*(y^(y>>27)) & mask(64-k));
        }
        Edges seen;
        for(U t=0;t<count;++t) {
            int left,right;
            if(!(std::cin>>left>>right)) throw std::runtime_error("missing predicted edge");
            seen.emplace(left,right);
        }
        if(seen.size()!=count || seen!=reference(c,raw,raw))
            throw std::runtime_error("full denominator pair mismatch");
        std::cout<<"{\"k\":"<<k<<",\"stride\":"<<stride<<",\"candidates\":"<<candidates
                 <<",\"entries\":"<<entries<<",\"pairs\":"<<count
                 <<",\"tested\":"<<raw.size()*raw.size()<<"}"<<std::endl;
    }
}

U reverse_word(U v,int n) {
    U r=0;
    for(int i=0;i<n;++i) {r=(r<<1)|(v&1); v>>=1;}
    return r;
}

void small(int n) {
    int k=(n+3)/6;
    U rng=837452+n, m=mask(n);
    U k1=(randword(rng)|1)&m,k2=(randword(rng)|1)&m,g=randword(rng)&m;
    Catalog c(n,k,k1,k2,g);
    auto f=[&](U x) {
        x&=m; U y=(x^(x>>c.model.a))*k1&m;
        return (y^(y>>c.model.b))*k2&m;
    };
    auto undo=[&](U x) {
        U y=c.model.unshift(c.second*x&m,c.model.b);
        return c.model.unshift(c.first*y&m,c.model.a);
    };
    U mh=m, ml=m;
    if(n%2) { mh^=2; ml^=4; }
    int half=(n+1)/2;
    std::vector<U> rev(1ull<<half);
    for(size_t i=0;i<rev.size();++i) rev[i]=reverse_word(i,half);
    auto observation=[&](U x,U y) {
        U reversed=((rev[x&mask(half)]<<half)|rev[x>>half])>>(2*half-n);
        return (y&mh)^(reversed&ml);
    };
    U target=randword(rng)&m;
    if(n%3==0) {U plant=randword(rng)&m; target=observation(f(plant),f(plant+g));}
    Basis basis{};
    for(int j=0;j<n;++j) basis[j]={(ml>>j&1)<<j,(mh>>j&1)<<(n-1-j)};
    Split chart(n,k,basis);
    Pair root{target&mh,reverse_word(target&~mh,n)};
    int N=1<<(k-chart.shared);
    std::vector<Pair> l(N),r(N);
    for(int i=0;i<N;++i) { l[i]=at(chart.axes,U(i)<<chart.shared); r[i]=at(chart.axes,U(i)<<k); }
    std::vector<U> solutions,brute;
    Stats total;
    U pairs=0, tiles=1ull<<(n-chart.inner);
    for(U t=0;t<tiles;++t) {
        Pair base=root^at(chart.axes,t<<chart.inner);
        std::vector<Anchor> ls,rs;
        for(int i=0;i<N;++i) {
            ls.push_back(c.anchor(base.l^l[i].l,false));
            rs.push_back(c.anchor(base.h^r[i].h,true));
        }
        Reporter run(c);
        run.run(ls,rs);
        if(t==0) {
            std::vector<U> x,y;
            for(int i=0;i<N;++i) {x.push_back(base.l^l[i].l);y.push_back(base.h^r[i].h);}
            if(run.edges!=reference(c,x,y)) throw std::runtime_error("small pair mismatch");
        }
        pairs+=run.edges.size();
        total.records+=run.stats.records; total.tests+=run.stats.tests;
        for(auto [i,j]:run.edges) for(int s=0;s<(1<<chart.shared);++s) {
            Pair point=base^l[i]^r[j]^at(chart.axes,s);
            U u=undo(point.l);
            if(f(u+g)==point.h) solutions.push_back(u);
        }
    }
    for(U u=0;u<=m;++u) if(observation(f(u),f(u+g))==target) brute.push_back(u);
    std::sort(solutions.begin(),solutions.end());
    if(solutions!=brute) throw std::runtime_error("forward solution mismatch");
    std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"shared\":"<<chart.shared<<",\"tiles\":"<<tiles
             <<",\"records\":"<<total.records<<",\"tests\":"<<total.tests
             <<",\"pairs\":"<<pairs<<",\"solutions\":"<<solutions.size()<<"}"<<std::endl;
}

int main(int argc,char** argv) {
    if(argc==2 && std::string(argv[1])=="native") native();
    else if(argc==2 && std::string(argv[1])=="denominator") denominator();
    else {
        int lo=argc>=2?std::stoi(argv[1]):12, hi=argc>=3?std::stoi(argv[2]):lo;
        if(lo<12 || hi>24 || lo>hi) throw std::runtime_error("expected widths 12..24");
        for(int n=lo;n<=hi;++n) small(n);
    }
}
