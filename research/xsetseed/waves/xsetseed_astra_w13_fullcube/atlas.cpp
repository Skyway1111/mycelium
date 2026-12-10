// Reuse the physical mixer, affine graph, and fixed-dimensional lattice index.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main wave12_audit_entry
#include "../xsetseed_astra_w12_affinesplit/audit.cpp"
#undef main
#pragma GCC diagnostic pop

struct Run { int lo, size; };
std::vector<Run> runs(U bits) {
    std::vector<Run> out;
    while (bits) {
        int lo=std::countr_zero(bits), size=std::countr_one(bits>>lo);
        out.push_back({lo,size});
        bits ^= mask(size)<<lo;
    }
    return out;
}

// Drop saturated axes from the key, keeping every inequality in the final check.
struct WordGrid {
    using Key = std::vector<U>;
    int n;
    struct Axis {U q, radius; int shift;};
    std::vector<Axis> axes,active;
    void add(U q,U radius) {
        int shift=radius>=(1ull<<(n-1))?n:std::bit_width(radius?radius-1:0);
        Axis a{q,radius,shift};
        axes.push_back(a);
        if(shift<n) active.push_back(a);
    }
    Key key(U v) const {
        Key k;
        for(auto a:active)k.push_back(((a.q*v)&mask(n))>>a.shift);
        return k;
    }
    bool passes(U v) const {
        for(auto a:axes) {
            U x=(v*a.q)&mask(n);
            if(std::min(x,(-x)&mask(n))>a.radius)return false;
        }
        return true;
    }
    template<class F> void neighbors(const Key& home,F use) const {
        Key k=home;
        auto walk=[&](auto&& self,size_t i)->void {
            if(i==k.size()){use(k);return;}
            U m=mask(n-active[i].shift);
            k[i]=home[i];self(self,i+1);
            k[i]=(home[i]+1)&m;self(self,i+1);
            if(m>1){k[i]=(home[i]-1)&m;self(self,i+1);}
        };
        walk(walk,0);
    }
};

struct Atlas {
    const Mixer& f;
    U pos, top, changed, cleared;
    int k, precision;
    // Each term is a shifted interval of one input digit and its modular phases.
    struct Term {int lo, size; Words offsets;};
    std::vector<Term> terms;
    std::vector<Run> gaps;

    Atlas(const Mixer& mix,U p,int q,const std::vector<std::pair<int,int>>& coefficient):
        f(mix),pos(p),k(std::popcount(p)) {
        int n=f.w.n,delta=n-int(std::bit_width(f.w.m^pos)),cut=n-delta;
        if (!delta || cut<=0 || !(q&1) || q<=0) throw std::runtime_error("atlas cuts");
        top=f.w.m^mask(cut);
        changed=top;
        precision=cut-std::countr_zero(pos);
        U num=0;
        for(auto [h,c]:coefficient) num+=U(c)<<h;
        if(((U(q)*f.i2-num)&mask(precision))!=0) throw std::runtime_error("invalid multiplier certificate");
        for(auto digit:runs(pos&~top)) for(auto [h,c]:coefficient) {
            int lo=digit.lo+h;
            if(lo>=cut || !c) continue;
            unsigned magnitude=c<0 ? 0u-unsigned(c) : unsigned(c);
            int padding=std::bit_width(magnitude-1);
            int size=std::min(digit.size+padding,cut-lo);
            changed|=mask(size)<<lo;
            Term term{lo,size,{}};
            Wide mod=Wide(1)<<(cut-lo), width=Wide(1)<<size;
            Wide end=Wide(c)*mask(digit.size);
            for(int j=0;j<q;++j) {
                Wide left=std::min(Wide(0),end)+j*mod, right=std::max(Wide(0),end)+j*mod;
                Wide first=-floordiv(-left,q), last=floordiv(right,q);
                if(first>last) continue;
                for(Wide block=floordiv(first,width);block<=floordiv(last,width);++block)
                    term.offsets.push_back((U(block)<<(lo+size))&mask(cut));
            }
            unique(term.offsets);
            terms.push_back(std::move(term));
        }
        U uncertain=0;
        for(U z=changed;z;z>>=f.w.b) uncertain|=z;
        cleared=f.w.m^uncertain;
        gaps=runs(f.w.m^changed);
    }
    U pack(U x) const {return gather(x,f.w.m^pos)|(gather(x,pos)<<(f.w.n-k));}
    U unpack(U x) const {return subset(x,f.w.m^pos)|subset(x>>(f.w.n-k),pos);}
    Words anchors(U x) const {
        Words bases{(f.i2*(x&~pos))&f.w.m};
        for(auto& t:terms) {
            Words next;
            for(U w:bases) for(U offset:t.offsets) next.push_back((w+offset)&f.w.m);
            unique(next);bases=std::move(next);
        }
        Words answer;
        for(U w:bases) {
            Words labels{0};
            for(auto gap:gaps) {
                // Maximum carry into the gap from the base and the bounded addends.
                Wide maximum=Wide(w&mask(gap.lo));
                for(auto& t:terms) if(t.lo<gap.lo) maximum+=Wide(mask(t.size))<<t.lo;
                U bound=std::min(U(maximum>>gap.lo),mask(gap.size));
                Words next;
                for(U v:labels) for(U c=0;c<=bound;++c)
                    next.push_back(v|((((w>>gap.lo)+c)&mask(gap.size))<<gap.lo));
                labels=std::move(next);
            }
            for(U z:labels) answer.push_back(f.w.unshift(z,f.w.b)&cleared);
        }
        unique(answer);return answer;
    }
};

int main(int argc,char** argv) try {
    if(argc!=10) throw std::runtime_error("n span K1 K2 G positions denominator matrix target|plant|uniform; numerator digits then phases on stdin");
    auto word=[&](int i){return std::stoull(argv[i],nullptr,0);};
    int n=std::stoi(argv[1]),span=std::stoi(argv[2]),q=std::stoi(argv[7]);
    if(n<2||n>64||span<1||span>n) throw std::runtime_error("width");
    U k1=word(3),k2=word(4),rng=0x779218ef38da571bull+n;
    if(!(k1&k2&1)) throw std::runtime_error("even multiplier");
    Mixer f{Model(n),k1,k2,word(5)&mask(n),inv(k1),inv(k2)};
    U pos=word(6);
    if(!pos || pos>=mask(n)) throw std::runtime_error("positions");
    int count;std::cin>>count;
    std::vector<std::pair<int,int>> digits;
    for(int i=0;i<count;++i) {int h,c;std::cin>>h>>c;if(h<0||h>=n) throw std::runtime_error("digit");digits.emplace_back(h,c);}
    Atlas atlas(f,pos,q,digits);
    Observation m(n,argv[8],0,0,rng);
    WordGrid grid{n};U multiple,radius;
    while(std::cin>>multiple>>radius) grid.add(multiple,radius);
    if(grid.axes.empty()) throw std::runtime_error("missing index");
    U seed=randword(rng)&mask(n);std::string arg=argv[9];
    bool plant=arg=="plant",audit=plant||arg=="uniform";
    U target=plant?m(f.f(seed),f.f(seed+f.g)):audit?(randword(rng)&mask(n)):word(9);
    if(!audit&&span<n) throw std::runtime_error("supplied targets use the full graph");
    Affine graph;
    for(int i=0;i<n;++i) {
        graph.insert(m.cols[0][i],{0,1ull<<i});
        graph.insert(m.cols[1][i],{1ull<<i,0});
    }
    if(int(graph.null.size())!=n) throw std::runtime_error("row rank");
    auto pack=[&](Pair p){return Pair{atlas.pack(p.h),atlas.pack(p.l)};};
    Basis basis{};for(int i=0;i<n;++i) basis[i]=pack(graph.null[i]);
    Split chart(n,atlas.k,basis);
    if(span<chart.inner||span-chart.inner>=64) throw std::runtime_error("graph slice");
    Pair root=pack(graph.solve(target));
    if(plant&&span<n) root=pack({f.f(seed+f.g),f.f(seed)})^at(chart.axes,randword(rng)&mask(span));
    Counts stats;stats.stream=!audit;
    if(audit) {
        U labels=n<=13?1ull<<(n-atlas.k):12;
        for(U i=0;i<labels;++i) {
            U label=n<=13?i:randword(rng)&mask(n-atlas.k);
            auto cover=atlas.anchors(atlas.unpack(label));
            for(U j=0;j<=mask(atlas.k);++j) {
                U x=atlas.unpack(label|(j<<(n-atlas.k)));
                if(!std::binary_search(cover.begin(),cover.end(),f.middle(x)&atlas.cleared))
                    throw std::runtime_error("missing middle word");
                ++stats.component_checks;
            }
        }
    }
    struct Hit {U anchor,phase;Pair delta;};
    Words oracle;
    U side=1ull<<(atlas.k-chart.shared), common=1ull<<chart.shared;
    std::vector<Pair> ls(side),rs(side),shared(common);
    for(U i=0;i<side;++i){ls[i]=at(chart.axes,i<<chart.shared);rs[i]=at(chart.axes,i<<atlas.k);}
    for(U i=0;i<common;++i)shared[i]=at(chart.axes,i);
    for(U blk=0;blk<(1ull<<(span-chart.inner));++blk) {
        Pair base=root^at(chart.axes,blk<<chart.inner);
        std::map<WordGrid::Key,std::vector<Hit>> table;
        for(Pair left:ls) for(U anchor:atlas.anchors(atlas.unpack(base.l^left.l))) {
            U phase=f.i1*anchor;table[grid.key(phase)].push_back({anchor,phase,left});++stats.records;
        }
        for(Pair right:rs) for(U anchor:atlas.anchors(atlas.unpack(base.h^right.h))) {
            U phase=f.i1*anchor-f.g;++stats.records;
            grid.neighbors(grid.key(phase),[&](const WordGrid::Key& cell) {
                ++stats.probes;
                auto bucket=table.find(cell);if(bucket==table.end()) return;
                for(auto hit:bucket->second) if(grid.passes(phase-hit.phase)) for(Pair both:shared) {
                    ++stats.checks;
                    Pair pt=base^hit.delta^right^both;
                    U l=atlas.unpack(pt.l),h=atlas.unpack(pt.h);
                    if((f.middle(l)&atlas.cleared)!=hit.anchor||(f.middle(h)&atlas.cleared)!=anchor) continue;
                    U u=f.undo(l);if(f.f(u+f.g)==h)stats.hit(u);
                }
            });
        }
    }
    if(!audit) return 0;
    if(span==64) throw std::runtime_error("audit uses finite slices");
    U points=1ull<<span;
    for(U i=0;i<points;++i) {
        if(span==n) {if(m(f.f(i),f.f(i+f.g))==target) oracle.push_back(i);}
        else {
            Pair p=root^at(chart.axes,i);
            U u=(f.undo(atlas.unpack(p.h))-f.g)&f.w.m;
            if(f.f(u)==atlas.unpack(p.l)) oracle.push_back(u);
        }
    }
    std::sort(stats.hits.begin(),stats.hits.end());std::sort(oracle.begin(),oracle.end());
    if(stats.hits!=oracle) throw std::runtime_error("seed lists differ");
    std::cout<<n<<','<<span<<','<<atlas.k<<','<<std::popcount(f.w.m^atlas.cleared)<<','<<atlas.precision
        <<','<<points<<','<<stats.records<<','<<stats.probes<<','<<stats.checks<<','<<stats.component_checks<<','<<oracle.size()<<'\n';
} catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
