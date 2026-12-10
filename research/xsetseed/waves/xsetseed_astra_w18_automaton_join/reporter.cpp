// Reuse affine-fiber elimination, independent projection kernels and matrix fixtures.
#define main previous_wave_driver
#include "../xsetseed_astra_w3_lll/solver.cpp"
#undef main
#include <map>
#include <set>

struct Mixer : Model {
    U k1, k2, i1, i2;
    Mixer(int n, U x, U y): Model(n), k1(x), k2(y), i1(inv(x)), i2(inv(y)) {}
    U mix(U u) const {
        u &= m;
        U y = ((u ^ (u >> a))*k1) & m;
        return ((y ^ (y >> b))*k2) & m;
    }
    U inverse(U x) const {
        return unshift((unshift(x*i2 & m,b)*i1) & m,a);
    }
};

struct Grid {
    U modulus_mask, visible;
    std::vector<std::pair<U,int>> axes;
    std::vector<std::pair<int,int>> runs;
    std::vector<U> selectors;

    std::vector<std::array<int,3>> digit_runs;
    std::vector<unsigned> owner;
    std::vector<std::vector<Vec>> product_links;
    unsigned left_shift=0;

    unsigned project(U word,bool rounded=false) const {
        unsigned tag=0;
        for (auto [lo,width,off]:digit_runs) {
            U v=word>>lo;
            if (rounded && lo) {
                U rem=word&mask(lo),half=1ull<<(lo-1);
                v+=rem>half || (rem==half && (v&1));
            }
            tag|=unsigned(v&mask(width))<<off;
        }
        return tag;
    }
    unsigned product_add(unsigned x,unsigned y) const {
        unsigned out=0;
        for (auto [lo,width,off]:digit_runs)
            out|=(((x>>off)+(y>>off)) & unsigned(mask(width)))<<off;
        return out;
    }
    void build_product(const Mixer& f,U stride) {
        int k=0;
        for (int i=0;i<f.n;) {
            if (!(visible>>i&1)) {++i;continue;}
            int lo=i;
            while (i<f.n && (visible>>i&1)) ++i;
            digit_runs.push_back({lo,i-lo,k});k+=i-lo;
        }
        if (k>20) throw std::runtime_error("large product group uses arbitrary-precision solver");
        unsigned size=1u<<k;
        auto radial=[&](int j) {
            std::vector<unsigned char> seen(size);
            long long limit=2ll*j*((1ll<<(f.n-f.a))-1);
            for (long long z=-limit;z<=limit;++z) seen[project(f.k1*U(z),true)]=1;
            for (auto [lo,width,off]:digit_runs) if (lo) {
                auto previous=seen;
                unsigned m=unsigned(mask(width));
                for (unsigned x=0;x<size;++x) if (previous[x]) {
                    unsigned base=x&~(m<<off);
                    for (int d=1-3*j;d<3*j;++d)
                        seen[base | ((((x>>off)+d)&m)<<off)]=1;
                }
            }
            std::vector<unsigned> elements;
            for (unsigned x=0;x<size;++x) if (seen[x])elements.push_back(x);
            return elements;
        };
        auto two=radial(2),five=radial(5);
        owner.assign(size,size);
        std::vector<unsigned> centers;
        for (unsigned x=0;x<size;++x) if (owner[x]==size) {
            centers.push_back(x);
            for (auto d:two) {
                auto& v=owner[product_add(x,d)];
                if (v==size)v=x;
            }
        }
        product_links.resize(size);
        for (auto c:centers) for (auto d:five) {
            unsigned dest=product_add(c,d);
            if (owner[dest]==dest)product_links[c].push_back({dest,0,0});
        }
        left_shift=project(f.k1*stride);
    }
    Vec cell(U v) const {
        Vec out{};
        for (size_t i=0;i<axes.size();++i) {
            auto [q,shift] = axes[i];
            out[i]=shift==64 ? 0 : (v*q & modulus_mask)>>shift;
        }
        return out;
    }
    std::vector<Vec> neighbors(Vec v) const {
        if (!owner.empty()) return product_links[v[0]];
        std::vector<Vec> result{v};
        for (size_t i=0;i<axes.size();++i) {
            int shift=axes[i].second;
            U last=shift==64 ? 0 : modulus_mask>>shift;
            auto before=result;
            for (auto w:before) {
                if (last) { w[i]=(v[i]+1)&last; result.push_back(w); }
                if (last>1) { w[i]=(v[i]-1)&last; result.push_back(w); }
            }
        }
        return result;
    }
    U edges(U v) const {
        U code=0;
        for (auto [start,length]:runs) {
            U x=(v>>start)&mask(length);
            U rotated=(x>>1)|((x&1)<<(length-1));
            code|=(x^rotated)<<start;
        }
        return code;
    }
};

struct Tag {Vec cell; U edges;};
struct Counts {U probes=0, lifts=0, duplicates=0;};
std::vector<U> report(const Mixer& f, const Grid& grid, const Split& split,
                      Pair base, U stride, int bits, Counts& stats) {
    int len=1<<(split.k-split.shared);
    std::vector<Pair> left(len),right(len),common(1<<split.shared);
    for (int i=0;i<len;++i) {
        left[i]=at(split.axes,U(i)<<split.shared);
        right[i]=at(split.axes,U(i)<<split.k);
    }
    for (size_t i=0;i<common.size();++i) common[i]=at(split.axes,i);
    auto tag=[&](U x,bool is_right) {
        U y=f.unshift(x*f.i2 & grid.modulus_mask,f.b);
        U v=(y & grid.visible)*f.i1;
        if (!grid.owner.empty()) {
            unsigned pt=grid.project(y);
            if (!is_right)pt=grid.product_add(pt,grid.left_shift);
            return Tag{{grid.owner[pt],0,0},grid.edges(v)};
        }
        return Tag{grid.cell(v-(is_right?stride:0)),grid.edges(v)};
    };
    std::set<U> answers;
    std::vector<Tag> ltags(len),rtags(len);
    std::vector<std::vector<Vec>> adj(len);
    Wide blocks=Wide(1)<<(bits-split.inner);
    for (Wide block=0;block<blocks;++block) {
        auto verify=[&](int l,int r) {
            Pair p=base^left[l]^right[r];
            for (Pair both:common) {
                auto x=p^both;
                ++stats.lifts;
                U u=f.inverse(x.l);
                if (f.mix(u+stride)==x.h && !answers.insert(u).second)
                    ++stats.duplicates;
            }
        };
        if (len==1) {
            // A singleton block can intersect all its signature keys directly.
            auto l=tag(base.l,false),r=tag(base.h,true);
            bool adjacent=true;
            if (!grid.owner.empty()) {
                const auto& neighbors=grid.product_links[r.cell[0]];
                adjacent=std::find(neighbors.begin(),neighbors.end(),l.cell)!=neighbors.end();
            } else for (size_t i=0;i<grid.axes.size();++i) {
                int shift=grid.axes[i].second;
                U last=shift==64 ? 0 : grid.modulus_mask>>shift;
                U diff=(l.cell[i]-r.cell[i])&last;
                if (std::min(diff,(-diff)&last)>1) adjacent=false;
            }
            if (adjacent) for (U sel:grid.selectors) {
                ++stats.probes;
                if (!((l.edges^r.edges)&sel)) {verify(0,0);break;}
            }
        } else {
            for (int i=0;i<len;++i) {
                ltags[i]=tag(base.l^left[i].l,false);
                rtags[i]=tag(base.h^right[i].h,true);
                adj[i]=grid.neighbors(rtags[i].cell);
            }
            using Key=std::pair<Vec,U>;
            for (U sel:grid.selectors) {
                std::map<Key,std::vector<int>> posts;
                for (int i=0;i<len;++i)
                    posts[{ltags[i].cell,ltags[i].edges&sel}].push_back(i);
                for (int j=0;j<len;++j) for (auto c:adj[j]) {
                    ++stats.probes;
                    auto it=posts.find({c,rtags[j].edges&sel});
                    if (it!=posts.end()) for (int i:it->second) verify(i,j);
                }
            }
        }
        if (block+1<blocks) base=base^split.axes[split.inner+std::countr_zero(U(block+1))];
    }
    return {answers.begin(),answers.end()};
}

int main(int argc,char**argv) try {
    if (argc!=2) throw std::runtime_error("expected one case file");
    std::ifstream in(argv[1]);
    int n,cut,bits; U rng,stride,k1,k2; std::string family;
    if (!(in>>n>>cut>>bits>>rng>>family>>stride>>k1>>k2) || n<8 || n>64 ||
            cut<0 || cut>20 || bits>n || !(k1&k2&1)) throw std::runtime_error("invalid header");
    Mixer f(n,k1,k2);
    Grid grid{mask(n-cut),0,{},{},{}};
    int nr,ns,na;
    in>>grid.visible>>nr;
    for (int j=0;j<nr;++j) {
        int s,l; in>>s>>l;
        if (s<0 || l<2 || s+l>n-f.a || (grid.visible&mask(s+l))!=mask(s+l))
            throw std::runtime_error("unobservable signature");
        for (int off:{0,f.a}) {
            U v=(stride>>(s+off))&mask(l);
            if (v && v!=mask(l)) throw std::runtime_error("nonconstant stride block");
        }
        grid.runs.emplace_back(s,l);
    }
    in>>ns;
    for (int j=0;j<ns;++j) {U s;in>>s;grid.selectors.push_back(s);}
    in>>na;
    if (na<1 || na>3) throw std::runtime_error("invalid grid dimension");
    for (int j=0;j<na;++j) {U q;int s;in>>q>>s;grid.axes.emplace_back(q,s);}
    U plant=randword(rng)&f.m;
    Pair planted{f.mix(plant+stride),f.mix(plant)};
    std::vector<Row> rows;
    if (family=="file") {
        rows.resize(n);
        for (auto& r:rows) in>>r.l>>r.h>>r.t;
    } else {
        rows=sample(n,rng,family=="empty"?"overlap":family,planted);
        if (family=="empty") rows[0].t^=1;
    }
    if (!in) throw std::runtime_error("incomplete case file");
    int product_geometry=0;
    in>>product_geometry;
    if (product_geometry && cut) grid.build_product(f,stride);
    auto graph=eliminate(rows,n);
    Split split(n,cut,graph.axes);
    if (bits<split.inner) throw std::runtime_error("short section");
    Pair base=(family=="file" || family=="empty")?graph.origin:planted;
    Counts stats;
    auto hits=report(f,grid,split,base,stride,bits,stats);
    if (family=="file") {
        for (U u:hits) std::cout<<u<<'\n';
        return 0;
    }
    std::vector<U> reference;
    Wide volume=Wide(1)<<bits;
    if (bits==n) {
        U lut[2][8][256]{}, target=0;
        for (int i=0;i<n;++i) {
            target|=U(rows[i].t)<<i;
            for (int j=0;j<n;++j) for (int side:{0,1})
                lut[side][j/8][1<<(j%8)]|=(((side?rows[i].h:rows[i].l)>>j)&1)<<i;
        }
        for (auto& side:lut) for (auto& byte:side) for (int j=1;j<256;++j)
            if (j&(j-1)) byte[j]=byte[j&(j-1)]^byte[j&-j];
        for (Wide i=0;i<volume;++i) {
            U u=U(i),l=f.mix(u),h=f.mix(u+stride),t=0;
            for (int j=0;j<(n+7)/8;++j) {
                t^=lut[0][j][l&255]^lut[1][j][h&255];l>>=8;h>>=8;
            }
            if (t==target) reference.push_back(u);
        }
    } else {
        Pair point=base;
        for (U i=0;i<U(volume);++i) {
            U u=(f.inverse(point.h)-stride)&f.m;
            if (f.mix(u)==point.l) reference.push_back(u);
            if (i+1<U(volume)) point=point^split.axes[std::countr_zero(i+1)];
        }
    }
    std::sort(reference.begin(),reference.end());
    if (hits!=reference) throw std::runtime_error("complete answer lists differ");
    std::cout<<n<<','<<cut<<','<<bits<<','<<family<<','<<nr<<','<<ns<<','
             <<stats.probes<<','<<stats.lifts<<','<<stats.duplicates<<','<<hits.size()<<'\n';
} catch (const std::exception& ex) {std::cerr<<ex.what()<<'\n';return 1;}
