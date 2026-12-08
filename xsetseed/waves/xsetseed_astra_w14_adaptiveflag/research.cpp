#include <bits/stdc++.h>

// The two prior reporters supply checked word arithmetic, elimination and exact digit tables.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main wave13_entry
#include "../xsetseed_astra_w13_densetile/dense.cpp"
#undef main
namespace w12 {
#define main wave12_entry
#include "../xsetseed_astra_w12_jointtile/joint.cpp"
#undef main
}
#pragma GCC diagnostic pop

using Flat = std::vector<D>;

static Flat linear_kernel(const Flat& basis, auto signature) {
    Elim eq;
    for (D v : basis) eq.add(signature(v), v);
    return eq.kernel;
}
static Flat complement(const Flat& part, const Flat& all) {
    RawBasis used;
    for (D v : part) if (!used.add(v)) throw std::runtime_error("dependent subspace");
    Flat out;
    for (D v : all) if (used.add(v)) out.push_back(v);
    return out;
}
static U distance(U value, int bits) {
    return std::min(value & mask(bits), -value & mask(bits));
}
static U magnitude(std::int64_t v) { return v < 0 ? -U(v) : U(v); }

struct Certificate {
    std::int64_t q,c,p;
    int bits;
    void check(const Instance& f) const {
        if (bits<1 || bits>f.n || !(q&c&p&1) ||
            ((U(q)*f.I-U(c)) & mask(bits)) || ((U(c)*f.J-U(p)) & mask(bits)))
            throw std::runtime_error("invalid slope certificate");
    }
};
struct FlagCounts {
    U tiles=0, blocks=0, live=0, tags=0, proposals=0, interval=0, pairs=0, same=0, capacity_bound=0;
};
static std::array<Flat,2> get_private(const Instance& f,int k) {
    std::array<Flat,2> axes;
    RawBasis span;
    for (int s=0;s<2;s++) for (int i=0;i<k;i++) {
        Pair v; std::cin >> v[0] >> v[1];
        if (((v[0]|v[1])&~f.w) || f.syndrome(v[0],v[1]) || (v[1-s]&mask(f.n-k)) || !span.add(pack(v)))
            throw std::runtime_error("invalid private directions");
        axes[s].push_back(pack(v));
    }
    return axes;
}
static void flag(const Instance& f,bool audit) {
    int k,whole,ordinary;
    Certificate z{};
    Pair given{};
    std::cin >> k >> whole >> ordinary >> z.bits >> z.q >> z.c >> z.p >> given[0] >> given[1];
    const int r=f.a/4,d=k-r,t=ordinary?d/2:d;
    if (r<1 || k<r || k>2*r || k>16 || ((given[0]|given[1])&~f.w) || f.syndrome(given[0],given[1])!=f.target)
        throw std::runtime_error("invalid flag dimensions or origin");
    z.check(f);
    if (ordinary ? (z.q!=1 || z.bits!=f.n) : z.bits>f.n-k)
        throw std::runtime_error("invalid cell modulus");
    const int coarse=z.bits, fine=std::min(f.n-k,coarse);
    if (coarse<r) throw std::runtime_error("more bins than residues");
    const U N=U(1)<<k, R=U(1)<<r, modfine=mask(fine);
    const D error=D(2)*magnitude(z.c)*mask(f.n-f.b);
    const D scaledW=D(magnitude(z.q))*f.W;
    const D radius=scaledW+error;
    const D block_radius=std::max(D(1)<<(coarse-r),scaledW)+error+
                         D(magnitude(z.p))*((D(1)<<(coarse-t))-1);
    const U prefix_mask=mask(coarse)^mask(coarse-t);
    auto axes=get_private(f,k);
    std::array<Flat,2> words;
    Flat both;
    for (int s=0;s<2;s++) {
        auto prefix=[&](U x){ return t ? (x&mask(coarse))>>(coarse-t) : U(0); };
        auto flat=linear_kernel(axes[s],[&](D v){
            auto p=unpack(v);
            return ordinary? prefix(p[0])|(prefix(p[1])<<t) : prefix(p[s]);
        });
        if (int(flat.size())<r) throw std::runtime_error("small flag kernel");
        flat.resize(r);
        auto extra=complement(flat,axes[s]);
        flat.insert(flat.end(),extra.begin(),extra.end());
        affine(flat,0,[&](D v){words[s].push_back(v);});
        both.insert(both.end(),axes[s].begin(),axes[s].end());
    }
    auto outer=complement(both,f.all.kernel);
    if (!whole) outer.clear();
    FlagCounts c; Count seeds(audit);
    affine(outer,pack(given),[&](D base){
        ++c.tiles;
        std::vector<D> hits,ref;
        Words want;
        for (U i=0;i<N;i+=R) for (U j=0;j<N;j+=R) {
            ++c.blocks;
            auto [x,y]=unpack(base^words[0][i]^words[1][j]);
            U center=U(z.p)*((y&prefix_mask)-(x&prefix_mask))-U(z.q)*f.g;
            bool live=distance(center,coarse)<=block_radius;
            if (audit) {
                for (U l=i;l<i+R;l++) for (U h=j;h<j+R;h++) {
                    ++c.pairs;
                    D raw=base^words[0][l]^words[1][h]; auto [lx,hx]=unpack(raw);
                    U vl=f.phase(lx),vh=f.phase(hx);
                    auto cell=[&](U v){return ((U(z.q)*v)&mask(coarse))>>(coarse-r);};
                    if (cell(vl)==cell(vh-f.g)) {
                        ++c.same; if (!live) throw std::runtime_error("pruned same cell");
                    }
                    if (f.close(vl,vh)) ref.push_back(raw);
                    U u=(unshift(vh,f.a)-f.g)&f.w;
                    if (f.f(u)==lx) want.push_back(u);
                }
            }
            if (!live) continue;
            ++c.live; c.capacity_bound+=R;
            for (U il=i;il<i+R;il+=R/2) for (U jh=j;jh<j+R;jh+=R/2) {
                c.tags+=R;
                std::vector<std::pair<U,U>> index;
                for (U h=jh;h<jh+R/2;h++)
                    index.emplace_back(U(z.p)*unpack(base^words[1][h])[1]&modfine,h);
                std::sort(index.begin(),index.end());
                for (U l=il;l<il+R/2;l++) {
                    U target=(U(z.p)*unpack(base^words[0][l])[0]+U(z.q)*f.g)&modfine;
                    auto range=[&](U lo,U hi) {
                        auto it=std::lower_bound(index.begin(),index.end(),std::pair{lo,U(0)});
                        for (;it!=index.end() && it->first<=hi;++it) {
                            ++c.proposals;
                            D raw=base^words[0][l]^words[1][it->second]; auto [lx,hx]=unpack(raw);
                            U vl=f.phase(lx);
                            if (!f.close(vl,f.phase(hx))) continue;
                            ++c.interval; if (audit) hits.push_back(raw);
                            U u=unshift(vl,f.a);
                            if (f.f(u+f.g)==hx) seeds.emit(u);
                        }
                    };
                    if (radius >= (D(1)<<(fine-1))) range(0,modfine);
                    else {
                        U lo=(target-U(radius))&modfine,hi=(target+U(radius))&modfine;
                        if (lo<=hi) range(lo,hi); else {range(lo,modfine);range(0,hi);}
                    }
                }
            }
        }
        if (audit) {
            std::sort(ref.begin(),ref.end()); std::sort(hits.begin(),hits.end());
            if (ref!=hits) throw std::runtime_error("interval sets disagree");
            if (!whole) seeds.check(std::move(want));
        }
    });
    if (!audit) return;
    if (whole) forward_oracle(f,seeds,f.w,0);
    std::cout<<"{\"tiles\":"<<c.tiles<<",\"blocks\":"<<c.blocks<<",\"live\":"<<c.live<<",\"tags\":"<<c.tags
             <<",\"proposals\":"<<c.proposals<<",\"interval\":"<<c.interval<<",\"same\":"<<c.same
             <<",\"capacity_upper\":"<<c.capacity_bound<<",\"pairs\":"<<c.pairs<<",\"oracle\":"<<seeds.oracle
             <<",\"seeds\":"<<seeds.seeds.size()<<"}\n";
}

struct GridAxis { U q; int shift; };
using Key=std::array<U,3>;
static void quotient(const Instance& f,bool audit,bool slope=false) {
    int cut,whole,axis_count; Pair given{};
    std::cin>>cut>>whole>>given[0]>>given[1]>>axis_count;
    if (cut<1 || cut>f.b || cut>14 || axis_count<0 || axis_count>3 ||
        (!whole && (((given[0]|given[1])&~f.w) || f.syndrome(given[0],given[1])!=f.target)))
        throw std::runtime_error("invalid quotient setup");
    const int bits=f.n-cut; U low=mask(bits);
    std::vector<GridAxis> grid(axis_count);
    for (auto& a:grid) {
        std::cin>>a.q>>a.shift;
        if (a.shift<0 || a.shift>=bits || bits-a.shift<2) throw std::runtime_error("invalid grid");
        D needed=D(distance(a.q,bits))*f.W;
        for (int round=1;round<=2;round++) {
            int pos=std::max(0,bits-round*f.b),len=f.n-round*f.b-pos;
            needed+=D(distance((a.q*f.I)<<pos,bits))*2*mask(len);
        }
        if (needed>(D(1)<<a.shift)) throw std::runtime_error("unsafe grid width");
    }
    Certificate certificate{};
    D slope_radius=0;
    if (slope) {
        std::cin>>certificate.bits>>certificate.q>>certificate.c>>certificate.p;
        certificate.check(f);
        if (certificate.bits>bits || axis_count) throw std::runtime_error("invalid slope chart");
        slope_radius=D(magnitude(certificate.q))*f.W+D(2)*magnitude(certificate.c)*mask(f.n-f.b);
    }
    auto axes=projected(f.all.kernel,pack({low,low}));
    Flat private_axes; std::array<Words,2> sides;
    for (int s=0;s<2;s++) {
        auto local=linear_kernel(axes,[&](D v){return unpack(v)[1-s];});
        affine(local,0,[&](D v){sides[s].push_back(unpack(v)[s]);});
        private_axes.insert(private_axes.end(),local.begin(),local.end());
    }
    Flat outer=complement(private_axes,axes);
    Elim high;
    for (int s=0;s<2;s++) for (int i=bits;i<f.n;i++) high.add(f.col[s][i],D(1)<<(64*s+i));
    int z=int(high.kernel.size());
    if (int(axes.size())!=f.n-z) throw std::runtime_error("wrong projected dimension");
    auto key=[&](U x,bool right) {
        U v=f.I*unshift(f.J*x&low,f.b)-(right?f.g:0);
        Key out{};
        for (size_t i=0;i<grid.size();i++) out[i]=((grid[i].q*v)&low)>>grid[i].shift;
        return out;
    };
    w12::Mixer mixer(f.n,cut,f.I,f.J,f.g);
    w12::Counts counts; w12::Profiles tables(mixer,counts,cut,cut,cut);
    Count result(audit);
    U tiles=0,lists=0,buckets=0,coarse=0,raw=0,det=0,oracle_pairs=0,raw_oracle=0;
    std::vector<D> intervals,expect,raw_hits,raw_want;
    D base=(whole?f.all.solve(f.target):pack(given))&pack({low,low});
    if (!whole) outer.clear();
    affine(outer,base,[&](D translation){
        ++tiles; auto [l0,h0]=unpack(translation);
        lists+=sides[0].size()+sides[1].size();
        if (slope) {
            U modulus=mask(certificate.bits);
            std::vector<std::pair<U,U>> ordered;
            for (U delta:sides[1]) {
                U h=h0^delta;
                ordered.emplace_back(U(certificate.p)*h&modulus,h);
            }
            std::sort(ordered.begin(),ordered.end());
            for (U delta:sides[0]) {
                U l=l0^delta;
                U center=(U(certificate.p)*l+U(certificate.q)*f.g)&modulus;
                auto range=[&](U lo,U hi) {
                    ++buckets;
                    auto it=std::lower_bound(ordered.begin(),ordered.end(),std::pair{lo,U(0)});
                    for (;it!=ordered.end() && it->first<=hi;++it) {
                        ++coarse; U h=it->second;
                        D origin=pack({l,h})^high.solve(f.target^f.syndrome(l,h));
                        affine(high.kernel,origin,[&](D point) {
                            ++raw; auto [x,y]=unpack(point); U vl=f.phase(x);
                            if (!f.close(vl,f.phase(y))) return;
                            ++det; if (audit) intervals.push_back(point);
                            U u=unshift(vl,f.a); if (f.f(u+f.g)==y) result.emit(u);
                        });
                    }
                };
                if (slope_radius>=(D(1)<<(certificate.bits-1))) range(0,modulus);
                else {
                    U lo=(center-U(slope_radius))&modulus,hi=(center+U(slope_radius))&modulus;
                    if (lo<=hi) range(lo,hi); else {range(lo,modulus);range(0,hi);}
                }
            }
        } else {
            std::map<Key,Words> index;
            for (U delta:sides[1]) { U h=h0^delta; index[key(h,true)].push_back(h); }
            for (U delta:sides[0]) {
                U l=l0^delta; Key here=key(l,false),probe{};
                auto walk=[&](auto&& self,size_t i)->void {
                    if (i<probe.size() && i<grid.size()) {
                        auto a=grid[i]; U bins=mask(bits-a.shift);
                        for (int offset=-1;offset<=1;offset++) {
                            probe[i]=(here[i]+offset)&bins; self(self,i+1);
                        }
                        return;
                    }
                    ++buckets; auto it=index.find(probe); if (it==index.end()) return;
                    for (U h:it->second) {
                        ++coarse;
                        U wl=f.J*l&low,wh=f.J*h&low;
                        w12::coarse(mixer,wl,wh,tables,counts,[&](U sl,U sh){
                            ++raw;
                            U x=f.k2*(wl|(sl<<bits))&f.w,y=f.k2*(wh|(sh<<bits))&f.w;
                            if (audit && !whole) raw_hits.push_back(pack({x,y}));
                            if (f.syndrome(x,y)!=f.target) return;
                            ++det;
                            if (audit) intervals.push_back(pack({x,y}));
                            U u=unshift(f.phase(x),f.a);
                            if (f.f(u+f.g)==y) result.emit(u);
                        });
                    }
                };
                walk(walk,0);
            }
        }
        if (audit && !whole) {
            Words seeds;
            for (U dl:sides[0]) for (U dh:sides[1]) {
                U l=l0^dl,h=h0^dh;
                if (!slope) for (U i=0;i<=mask(cut);i++) {
                    U x=l|(i<<bits),vl=f.phase(x);
                    for (U j=0;j<=mask(cut);j++) {
                        U y=h|(j<<bits); ++raw_oracle;
                        if (f.close(vl,f.phase(y))) raw_want.push_back(pack({x,y}));
                    }
                }
                D origin=pack({l,h})^high.solve(f.target^f.syndrome(l,h));
                affine(high.kernel,origin,[&](D v){
                    ++oracle_pairs; auto [x,y]=unpack(v);U vh=f.phase(y);
                    if (f.close(f.phase(x),vh)) expect.push_back(v);
                    U u=(unshift(vh,f.a)-f.g)&f.w;
                    if (f.f(u)==x) seeds.push_back(u);
                });
            }
            std::sort(raw_hits.begin(),raw_hits.end()); std::sort(raw_want.begin(),raw_want.end());
            if (raw_want!=raw_hits) throw std::runtime_error("raw interval sets differ");
            result.check(std::move(seeds));
        }
    });
    if (!audit) return;
    if (whole) {
        affine(f.all.kernel,f.all.solve(f.target),[&](D v){
            ++oracle_pairs; auto [x,y]=unpack(v);
            if (f.close(f.phase(x),f.phase(y))) expect.push_back(v);
        });
        forward_oracle(f,result,f.w,0);
    }
    std::sort(intervals.begin(),intervals.end());std::sort(expect.begin(),expect.end());
    if (intervals!=expect) throw std::runtime_error("physical interval sets disagree");
    std::cout<<"{\"tiles\":"<<tiles<<",\"z\":"<<z<<",\"axes\":"<<grid.size()<<",\"left\":"<<sides[0].size()
             <<",\"right\":"<<sides[1].size()<<",\"lists\":"<<lists<<",\"buckets\":"<<buckets
             <<",\"coarse\":"<<coarse<<",\"terms\":"<<counts.table_terms<<",\"raw\":"<<raw
             <<",\"interval\":"<<det<<",\"pairs\":"<<oracle_pairs<<",\"raw_oracle\":"<<raw_oracle
             <<",\"oracle\":"<<result.oracle<<",\"seeds\":"<<result.seeds.size()<<"}\n";
}

static void halo(const Instance& f) {
    int k; Pair given{};
    std::cin>>k>>given[0]>>given[1];
    if (k<1 || k>12 || ((given[0]|given[1])&~f.w) || f.syndrome(given[0],given[1])!=f.target)
        throw std::runtime_error("invalid halo chart");
    auto directions=get_private(f,k);
    std::array<Flat,2> side;
    for (int s=0;s<2;s++) affine(directions[s],0,[&](D v){side[s].push_back(v);});
    int N=1<<k,R=1<<(f.a/4);
    if (R>N) throw std::runtime_error("invalid halo cut");
    Words left;
    for (D p:side[0]) for (D q:side[1]) left.push_back(f.phase(unpack(pack(given)^p^q)[0]));
    std::sort(left.begin(),left.end()); left.erase(std::unique(left.begin(),left.end()),left.end());
    U same=0,det=0,matching=0,seeds=0,fixed_same=0,arc_matches=0,extra_cuts=0,positive_blocks=0;
    for (int i=0;i<N;i+=R) for (int j=0;j<N;j+=R) {
        std::vector<std::vector<int>> accepted(R);
        struct Edge {U lo,hi; int l,h;};
        std::vector<Edge> initial;
        bool positive=false;
        for (int l=i;l<i+R;l++) for (int h=j;h<j+R;h++) {
            auto [x,y]=unpack(pack(given)^side[0][l]^side[1][h]);
            U vl=f.phase(x),vh=f.phase(y),v=(vh-f.g)&f.w;
            auto pos=std::lower_bound(left.begin(),left.end(),v);
            U above=pos==left.end()?left.front():*pos;
            U below=pos==left.begin()?left.back():*std::prev(pos);
            bool member=std::min((above-v)&f.w,(v-below)&f.w)<=f.W;
            if (k<=4) {
                bool slow=std::any_of(left.begin(),left.end(),[&](U z){return f.close(z,vh);});
                if (member!=slow) throw std::runtime_error("halo membership");
            }
            if (member) {++same;accepted[l-i].push_back(h-j);}
            if ((vl>>(f.n-f.a/4))==(v>>(f.n-f.a/4)))
                initial.push_back({std::min(vl,v),std::max(vl,v),l-i,h-j});
            if (f.close(vl,vh)) {
                if (!member) throw std::runtime_error("lost interval hit in halo");
                ++det; positive=true;
            }
            U seed=(unshift(vh,f.a)-f.g)&f.w;
            if (f.f(seed)==x) {if (!member) throw std::runtime_error("lost seed");++seeds;}
        }
        auto max_match=[&](const auto& adj) {
            U total=0; std::vector<int> partner(R,-1);
            for (int l=0;l<R;l++) {
                std::vector<bool> seen(R);
                auto augment=[&](auto&& self,int p)->bool{
                    for (int q:adj[p]) {
                        if (seen[q]) continue;
                        seen[q]=true;
                        if (partner[q]==-1 || self(self,partner[q])) {partner[q]=p;return true;}
                    }
                    return false;
                };
                total+=augment(augment,l);
            }
            return total;
        };
        matching+=max_match(accepted); fixed_same+=initial.size();
        if (positive) {arc_matches+=R;++positive_blocks;continue;}
        std::set<U> cuts;
        auto cut=[&](const Edge& edge) {
            auto it=cuts.upper_bound(edge.lo); return it!=cuts.end() && *it<=edge.hi;
        };
        for (auto edge:initial) if (!cut(edge) && int(cuts.size())<2*R) cuts.insert(edge.hi);
        extra_cuts+=cuts.size();
        for (auto& row:accepted) row.clear();
        U left_edges=0;
        for (auto edge:initial) if (!cut(edge)) {++left_edges;accepted[edge.l].push_back(edge.h);}
        if (left_edges>(initial.size()>size_t(2*R)?initial.size()-2*R:0))
            throw std::runtime_error("adaptive arc accounting");
        arc_matches+=max_match(accepted);
    }
    std::cout<<"{\"pairs\":"<<U(N)*N<<",\"left_words\":"<<left.size()<<",\"same\":"<<same
             <<",\"matching\":"<<matching<<",\"fixed_same\":"<<fixed_same<<",\"extra_cuts\":"<<extra_cuts
             <<",\"arc_capacity\":"<<arc_matches<<",\"positive_blocks\":"<<positive_blocks<<",\"interval\":"<<det<<",\"seeds\":"<<seeds<<"}\n";
}
#include "guarded.hpp"

int main(int argc,char** argv) try {
    if (argc<2) throw std::runtime_error("choose quotient, slope, flag, guarded or halo");
    Instance f; bool audit=argc>2 && std::string_view(argv[2])=="audit";
    std::string_view mode=argv[1];
    if (mode=="flag") flag(f,audit);
    else if (mode=="quotient" || mode=="slope") quotient(f,audit,mode=="slope");
    else if (mode=="guarded") guarded(f,audit);
    else if (mode=="halo") halo(f);
    else throw std::runtime_error("unknown entry point");
    if (!std::cin) throw std::runtime_error("truncated input");
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
