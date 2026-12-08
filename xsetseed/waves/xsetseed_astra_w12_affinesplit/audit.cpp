// Exact forward bucket join and inverse interval joins, for 12..64-bit words.
#include "../xsetseed_astra_w2_invgraph/common.hpp"
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <tuple>
using Words = std::vector<U>;
using Wide = __int128_t;
using PackedType = __uint128_t;

struct Mixer {
    Model w;
    U k1, k2, g, i1, i2;
    U f(U u) const {
        u &= w.m;
        U y=((u^(u>>w.a))*k1)&w.m;
        return ((y^(y>>w.b))*k2)&w.m;
    }
    U middle(U x) const { return w.unshift((x*i2)&w.m,w.b); }
    U undo(U x) const { return w.unshift((middle(x)*i1)&w.m,w.a); }
};

struct Observation {
    int n;
    std::array<std::array<U,64>,2> cols{};
    U lut[2][8][256]{};
    Observation(int width,const std::string& family,int p,int r,U& rng):n(width) {
        auto mix=random_matrix(n,rng);
        if(family=="input") {
            for(int row=0;row<n;++row) for(int branch=0;branch<2;++branch) {
                std::string token;
                if(!(std::cin>>token)) throw std::runtime_error("missing input matrix row");
                U bits=std::stoull(token,nullptr,0);
                if(bits&~mask(n)) throw std::runtime_error("matrix row outside word width");
                while(bits) {cols[branch][std::countr_zero(bits)]|=1ull<<row;bits&=bits-1;}
            }
        } else if(family=="aligned") {
            for(int branch=0;branch<2;++branch) {
                auto low=random_matrix(p,rng),high=random_matrix(n-p,rng);
                for(int i=0;i<n;++i) {
                    U col=i<p ? low.col[i]|((randword(rng)&mask(n-p))<<p) : high.col[i-p]<<p;
                    cols[branch][i]=lin(mix.col,col);
                }
            }
        } else if(family=="prefix") {
            int low=0, high=0;
            for(int branch=0;branch<2;++branch) for(int i=0;i<n;++i) {
                U col=randword(rng)&mask(n);
                if(i<p) {
                    if(low<r) col=(col&~mask(r))|(1ull<<low);
                    ++low;
                } else {
                    col &= ~mask(r);
                    if(high<n-r) col=1ull<<(r+high);
                    ++high;
                }
                cols[branch][i]=lin(mix.col,col);
            }
        } else {
            for(int branch=0;branch<2;++branch) {
                auto domain=random_matrix(n,rng);
                for(int i=0;i<n;++i) {
                    U col=domain.col[i];
                    if(family=="singular") col &= ~(3ull<<(2*branch));
                    cols[branch][i]=lin(mix.col,col);
                }
            }
            if(family=="shared") cols[1]=cols[0];
            if(family=="leftonly") cols[1].fill(0);
        }
        for(int j=0;j<2;++j) for(int byte=0;byte<8;++byte)
            for(int x=1;x<256;++x) lut[j][byte][x]=lut[j][byte][x&(x-1)]^cols[j][8*byte+std::countr_zero(unsigned(x))];
    }
    U operator()(U l,U h) const {
        U v=0;
        for(int i=0;i*8<n;++i) {v^=lut[0][i][l&255]^lut[1][i][h&255];l>>=8;h>>=8;}
        return v;
    }
};
struct Affine {
    std::array<U,64> piv{};
    std::array<Pair,64> rep{};
    std::vector<Pair> null;
    void insert(U v,Pair x) {
        while(v) {int i=63-std::countl_zero(v);
            if(!piv[i]) {piv[i]=v;rep[i]=x;return;}
            v^=piv[i];x=x^rep[i];
        }
        null.push_back(x);
    }
    Pair solve(U v) const {
        Pair x;
        while(v) {int i=63-std::countl_zero(v);
            if(!piv[i]) throw std::runtime_error("unreachable affine target");
            v^=piv[i];x=x^rep[i];
        }
        return x;
    }
};
U subset(U value,U positions) {
    U result=0;
    while(positions) {if(value&1) result|=positions&-positions; value>>=1;positions&=positions-1;}
    return result;
}
U gather(U value,U positions) {
    U result=0,bit=1;
    while(positions) {if(value&(positions&-positions)) result|=bit;bit<<=1;positions&=positions-1;}
    return result;
}
struct Counts {
    U points=0,records=0,probes=0,checks=0,component_checks=0;
    bool stream=false;
    Words hits;
    void hit(U seed) {
        if(stream) std::cout<<seed<<'\n';
        else hits.push_back(seed);
    }
};
Wide floordiv(Wide x,Wide y) {return x>=0?x/y:-((-x+y-1)/y);}
void unique(Words& a) {std::sort(a.begin(),a.end());a.erase(std::unique(a.begin(),a.end()),a.end());}

struct Chart {
    const Mixer& f;
    bool safe,proxy;
    int k,ell,topbits;
    U positions,allowedX,clear,highmask;
    int numerator,denominator,sign;
    U pack(U x) const {
        if(proxy) x=f.w.unshift(x,f.w.b);
        return gather(x,clear)|(gather(x,positions)<<(f.w.n-k));
    }
    U unpack(U x) const {
        U v=subset(x,clear)|subset(x>>(f.w.n-k),positions);
        return proxy?(v^(v>>f.w.b)):v;
    }
    Words anchors(U x) const {
        Words ans;
        auto safe_anchor=[&](U mu) {
            U w=((x^mu)+(f.i2-U(sign))*x)&f.w.m;
            ans.push_back(f.w.unshift(w,f.w.b)&highmask);
        };
        if(safe) {
            if(sign==1) safe_anchor(0);
            else {
                U fixed=x&~allowedX;
                for(int v=0;v<f.w.n;++v) {
                    U bit=1ull<<v;
                    if((fixed|allowedX)&bit) safe_anchor(f.w.m^mask(v+1));
                    if(fixed&bit) break;
                }
                if(!fixed) safe_anchor(0);
            }
        } else {
            int start=std::countr_zero(positions);
            U workmask=mask(f.w.n-topbits);
            U base=((x&workmask)>>start)&~mask(k-topbits), bias=(f.i2*(x&mask(start)))&workmask;
            Wide offset=Wide(denominator)*(bias>>start);
            Wide left=Wide(numerator)*base+offset, right=Wide(numerator)*(base+mask(k-topbits))+offset;
            if(left>right) std::swap(left,right);
            Wide mod=Wide(1)<<(f.w.n-topbits-start), block=Wide(denominator)<<ell;
            for(int j=0;j<denominator;++j) {
                Wide last=floordiv(right+j*mod,block);
                for(Wide i=floordiv(left+j*mod,block);i<=last;++i) {
                    U w=((U(i)<<(ell+start))&workmask)|(bias&mask(start));
                    ans.push_back(f.w.unshift(w,f.w.b)&highmask);
                }
            }
        }
        unique(ans);return ans;
    }
};
using Cell=std::array<U,7>;
struct Grid {
    int n,dim;Cell q{},shift{},bins{},radius{};
    Cell key(U v) const {
        Cell a{};
        for(int i=0;i<dim;++i) if(shift[i]<U(n)) a[i]=((q[i]*v)&mask(n))>>shift[i];
        return a;
    }
    bool passes(U difference) const {
        for(int i=0;i<dim;++i) {U x=(q[i]*difference)&mask(n);if(std::min(x,(-x)&mask(n))>radius[i]) return false;}
        return true;
    }
    template<class F> void neighbors(const Cell& home,F use) const {
        Cell current=home;
        auto visit=[&](auto&& self,int i)->void {
            if(i==dim){use(current);return;}
            current[i]=home[i];self(self,i+1);
            if(bins[i]>=1){current[i]=(home[i]+1)&bins[i];self(self,i+1);}
            if(bins[i]>=2){current[i]=(home[i]-1)&bins[i];self(self,i+1);}
        };
        visit(visit,0);
    }
};

Counts chart_solve(const Chart& c,const Grid& grid,const Observation& m,U target,int span,U planted,U& rng,Words& oracle,bool plant_origin,bool audit) {
    auto& f=c.f;int n=f.w.n;Affine graph;
    for(int branch=0;branch<2;++branch) for(int i=0;i<n;++i) {
        U x=1ull<<i;graph.insert(m.cols[branch][i],branch?Pair{x,0}:Pair{0,x});
    }
    if(int(graph.null.size())!=n) throw std::runtime_error("matrix rank");
    auto packed=[&](Pair p){return Pair{c.pack(p.h),c.pack(p.l)};};
    Basis original{};for(int i=0;i<n;++i) original[i]=packed(graph.null[i]);
    Split chart(n,c.k,original);
    if(span<chart.inner||span>n) throw std::runtime_error("chart span");
    Pair root=packed(graph.solve(target));
    if(span<n) {
        if(plant_origin) root=packed({f.f(planted+f.g),f.f(planted)});
        root=root^at(chart.axes,randword(rng)&mask(span));
    }
    size_t side=1ull<<(c.k-chart.shared),common=1ull<<chart.shared;
    std::vector<Pair> left(side),right(side),shared(common);
    for(size_t i=0;i<side;++i) {left[i]=at(chart.axes,U(i)<<chart.shared);right[i]=at(chart.axes,U(i)<<c.k);}
    for(size_t i=0;i<common;++i) shared[i]=at(chart.axes,i);
    Counts stats;stats.stream=!audit;stats.points=span==64?0:1ull<<span;
    U actualmask=c.highmask, sample=0xcc1c4ac12ull+U(n);
    U cosets=n<=14?1ull<<(n-c.k):8;
    for(U i=0;audit&&i<cosets;++i) {
        U label=n<=14?i:randword(sample)&mask(n-c.k);
        auto cover=c.anchors(c.unpack(label));
        for(U v=0;v<(1ull<<c.k);++v) {
            U x=c.unpack(label|(v<<(n-c.k)));
            if(!std::binary_search(cover.begin(),cover.end(),f.middle(x)&actualmask))
                throw std::runtime_error("missing true middle anchor");
            ++stats.component_checks;
        }
    }
    struct Record{U label,phase;size_t i;};
    for(U block=0;block<(1ull<<(span-chart.inner));++block) {
        Pair base=root^at(chart.axes,block<<chart.inner);
        std::map<Cell,std::vector<Record>> index;
        for(size_t i=0;i<side;++i) for(U a:c.anchors(c.unpack(base.l^left[i].l))) {
            U phase=f.i1*a;index[grid.key(phase)].push_back({a,phase,i});++stats.records;
        }
        for(auto b:right) for(U a:c.anchors(c.unpack(base.h^b.h))) {
            U phase=f.i1*a-f.g;++stats.records;
            grid.neighbors(grid.key(phase),[&](Cell key){
                ++stats.probes;auto it=index.find(key);if(it==index.end()) return;
                for(auto rec:it->second) if(grid.passes(phase-rec.phase)) for(auto s:shared) {
                    ++stats.checks;auto pt=base^left[rec.i]^b^s;
                    U xl=c.unpack(pt.l),xh=c.unpack(pt.h);
                    if((f.middle(xl)&actualmask)!=rec.label||(f.middle(xh)&actualmask)!=a) continue;
                    U u=f.undo(xl);if(f.f(u+f.g)==xh) stats.hit(u);
                }
            });
        }
    }
    if(audit&&span<n) for(U i=0;i<stats.points;++i) {
        Pair pt=root^at(chart.axes,i);U hi=c.unpack(pt.h),lo=c.unpack(pt.l);
        U u=(f.undo(hi)-f.g)&f.w.m;
        if(f.f(u)==lo) oracle.push_back(u);
    }
    return stats;
}

struct Entry{U u,l,h;};
struct Band{int start,width;bool side;};
std::vector<Band> bands(const Model& f,U varying) {
    int count=std::popcount(varying),best=1000,cut=0;
    for(int v=0;v<=f.a;++v) {
        int here=0;for(int j=0;j<f.n;++j) if(j%f.a<v) here+=(varying>>j)&1;
        if(std::abs(2*here-count)<best) {best=std::abs(2*here-count);cut=v;}
    }
    std::vector<Band> bs;
    for(int j=0;j<f.n;++j) {
        bool side=(j%f.a)>=cut;
        if(bs.empty()||bs.back().side!=side) bs.push_back({j,0,side});
        ++bs.back().width;
    }
    return bs;
}
std::vector<Entry> band_list(const Mixer& f,const std::vector<Band>& bs,bool side,unsigned trace,U varying,U fixed) {
    U owned=0;for(auto b:bs) if(b.side==side) owned|=mask(b.width)<<b.start;
    U active=owned&varying;std::vector<Entry> list;
    for(U sub=active;;sub=(sub-1)&active) {
        U lo=(fixed&owned)|sub,hi=0;bool ok=true;
        for(unsigned i=0;i<bs.size();++i) if(bs[i].side==side) {
            auto b=bs[i];U digit=mask(b.width);
            Wide sum=Wide((lo>>b.start)&digit)+((f.g>>b.start)&digit)+(i?((trace>>(i-1))&1):0);
            if(i+1<bs.size()&&U(sum>>b.width)!=((trace>>i)&1)) {ok=false;break;}
            hi|=(U(sum)&digit)<<b.start;
        }
        if(ok) list.push_back({lo,(lo^(lo>>f.w.a))*f.k1&f.w.m,(hi^(hi>>f.w.a))*f.k1&f.w.m});
        if(!sub) break;
    }
    return list;
}
Counts forward(const Mixer& f,const Observation& m,U target,int p,int r,U varying,U fixed,bool refined=false,bool audit=true) {
    int n=f.w.n;U digit=mask(p);auto bs=bands(f.w,varying);
    Affine exterior;
    for(int branch=0;branch<2;++branch) for(int i=p;i<n;++i) exterior.insert(m.cols[branch][i],{});
    auto reduce=[&](U v) {for(int i=n-1;i>=0;--i) if((v>>i)&1) v^=exterior.piv[i];return v;};
    int rank=0;for(U v:exterior.piv) rank+=(v!=0);
    if(n-rank!=r) throw std::runtime_error("wrong localized row rank");
    Affine low;
    for(int j=0;j<2*p;++j) low.insert(reduce(m.cols[j/p][j%p]),j<p?Pair{0,1ull<<j}:Pair{1ull<<(j-p),0});
    Pair origin=low.solve(reduce(target));std::vector<Pair> ws{origin};
    for(auto v:low.null){auto before=ws.size();for(size_t j=0;j<before;++j) ws.push_back(ws[j]^v);}
    for(auto& w:ws) {w.l=(w.l*f.i2)&digit;w.h=(w.h*f.i2)&digit;}
    auto type=[&](U l,U h){return PackedType(l&digit)|(PackedType((l>>f.w.b)&digit)<<p)|
        (PackedType(h&digit)<<(2*p))|(PackedType((h>>f.w.b)&digit)<<(3*p));};
    Counts stats;stats.stream=!audit;stats.points=std::popcount(varying)==64?0:1ull<<std::popcount(varying);
    auto join=[&](const std::vector<Entry>& a,const std::vector<Entry>& b) {
        if(a.empty()||b.empty()) return;
        stats.records+=a.size()+b.size();
        if(audit&&(refined||std::popcount(varying)<=12)) for(auto x:a) for(auto y:b) {
            U u=x.u|y.u,hi=(u+f.g)&f.w.m;
            if(((x.l+y.l)&f.w.m)!=(((u^(u>>f.w.a))*f.k1)&f.w.m) ||
               ((x.h+y.h)&f.w.m)!=(((hi^(hi>>f.w.a))*f.k1)&f.w.m))
                throw std::runtime_error("middle words do not separate");
            ++stats.component_checks;
        }
        std::map<PackedType,std::vector<Entry>> aa,bb;
        for(auto e:a) aa[type(e.l,e.h)].push_back(e);
        for(auto e:b) bb[type(e.l,e.h)].push_back(e);
        for(auto& [key,group]:aa) for(auto w:ws) for(U yl=0;yl<=digit;++yl) for(U yh=0;yh<=digit;++yh) for(unsigned carries=0;carries<4;++carries) {
            U bl=(yl-key)&digit, bh=(yh-(key>>(2*p)))&digit;
            U al=((yl^w.l)-(key>>p)-(carries&1))&digit, ah=((yh^w.h)-(key>>(3*p))-(carries>>1))&digit;
            PackedType need=bl|(PackedType(al)<<p)|(PackedType(bh)<<(2*p))|(PackedType(ah)<<(3*p));++stats.probes;
            auto it=bb.find(need);if(it==bb.end()) continue;
            for(auto x:group) for(auto y:it->second) {
                ++stats.checks;U cut=mask(f.w.b);
                U cl=((x.l&cut)+(y.l&cut))>>f.w.b,ch=((x.h&cut)+(y.h&cut))>>f.w.b;
                if((cl|(ch<<1))!=carries) continue;
                U seed=x.u|y.u;
                if(m(f.f(seed),f.f(seed+f.g))==target) stats.hit(seed);
            }
        }
    };
    if(refined) {
        // The caller supplies a physical trace with no adjacent free shift vertices.
        U baseL=f.k1*(fixed^(fixed>>f.w.a))&f.w.m;
        U high=(fixed+f.g)&f.w.m,baseH=f.k1*(high^(high>>f.w.a))&f.w.m;
        int d=std::popcount(varying);U owned=subset(mask(d/2),varying);
        auto unary=[&](U bits,bool takebase) {
            std::vector<Entry> items;
            for(U sub=bits;;sub=(sub-1)&bits) {
                U raw=fixed|sub,h=(raw+f.g)&f.w.m;
                U yl=f.k1*(raw^(raw>>f.w.a)),yh=f.k1*(h^(h>>f.w.a));
                items.push_back({sub|(takebase?fixed:0),(yl-(takebase?0:baseL))&f.w.m,(yh-(takebase?0:baseH))&f.w.m});
                if(!sub) break;
            }
            return items;
        };
        join(unary(owned,true),unary(varying^owned,false));
    } else for(unsigned c=0;c<(1u<<(bs.size()-1));++c)
        join(band_list(f,bs,false,c,varying,fixed),band_list(f,bs,true,c,varying,fixed));
    return stats;
}
int main(int argc,char** argv) try {
    if(argc!=16) throw std::runtime_error("mode n span k ell positions k1 k2 stride family planted p q sign rowrank; grid axes on stdin");
    std::string mode=argv[1],family=argv[10];int n=std::stoi(argv[2]),span=std::stoi(argv[3]),k=std::stoi(argv[4]),ell=std::stoi(argv[5]);
    if(n<2||n>64||span<1||span>n) throw std::runtime_error("invalid width or slice");
    if(mode!="forward"&&mode!="refined"&&mode!="safe"&&mode!="noise"&&mode!="rational"&&mode!="mixed")
        throw std::runtime_error("unknown solver mode");
    auto number=[&](int i){return std::stoull(argv[i],nullptr,0);};
    U pos=number(6),k1=number(7),k2=number(8),g=number(9),rng=0xb5b461ad87ddc9c1ull+n;
    Mixer f{Model(n),k1,k2,g,inv(k1),inv(k2)};int sign=std::stoi(argv[14]),r=std::stoi(argv[15]);
    std::string targetarg=argv[11];
    bool supplied=targetarg.starts_with("t=");
    bool raw=mode=="forward"||mode=="refined",isplant=!supplied&&std::stoi(targetarg);
    if(!(k1&1)||!(k2&1)) throw std::runtime_error("multipliers must be odd");
    if(raw&&(ell<1||ell>std::min(f.w.b,n-f.w.b)||r<0||r>2*ell))
        throw std::runtime_error("invalid prefix cut");
    if(!raw&&(k<1||k>=n||std::popcount(pos)!=k||(pos&~f.w.m)||ell<0||ell>=n))
        throw std::runtime_error("invalid output chart");
    Observation m(n,family,ell,r,rng);U plant=randword(rng)&f.w.m,vary=f.w.m;
    if(mode=="refined") {
        vary=pos;span=std::popcount(vary);plant&=vary;f.g=f.w.m^vary;
        if(vary&(vary>>f.w.a)) throw std::runtime_error("unrefined example");
    } else if(raw&&span<n) {
        vary=0;while(std::popcount(vary)<span) vary|=1ull<<(randword(rng)%n);
    }
    U fixed=plant&~vary;
    U t=isplant?m(f.f(plant),f.f(plant+f.g)):randword(rng)&f.w.m;
    if(supplied) t=std::stoull(targetarg.substr(2),nullptr,0);
    if(t&~f.w.m) throw std::runtime_error("target outside word width");
    Counts stats;Words oracle;
    if(raw) stats=forward(f,m,t,ell,r,vary,fixed,mode=="refined",!supplied);
    else {
        bool safe=mode=="safe", noise=mode=="noise";
        int topbits=mode=="mixed"?n-int(std::bit_width(f.w.m^pos)):0;
        U middlebits=pos;
        if(noise) {
            U top=mask(ell)<<(n-ell);
            for(U copies=top;copies;copies>>=f.w.b) middlebits|=copies;
        } else if(!safe) {
            U varied=mask(ell)<<std::countr_zero(pos);
            if(topbits) varied|=mask(topbits)<<(n-topbits);
            middlebits=0;
            for(U copies=varied;copies;copies>>=f.w.b) middlebits|=copies;
        }
        Chart c{f,safe||noise,safe,k,ell,topbits,pos,safe?(pos|(pos>>f.w.b)):pos,
                f.w.m^pos,f.w.m^middlebits,std::stoi(argv[12]),std::stoi(argv[13]),sign};
        Grid grid{n,0};
        U q,radius;while(std::cin>>q>>radius) {
            int i=grid.dim++;if(i>=int(grid.q.size())) throw std::runtime_error("too many grid axes");
            grid.q[i]=q;grid.radius[i]=radius;
            grid.shift[i]=radius>=(1ull<<(n-1))?n:std::bit_width(radius?radius-1:0);
            grid.bins[i]=mask(n-grid.shift[i]);
        }
        if(grid.dim<1) throw std::runtime_error("missing grid");
        stats=chart_solve(c,grid,m,t,span,plant,rng,oracle,isplant,!supplied);
    }
    if(supplied) return 0;
    if(raw||span==n) for(U z=vary;;z=(z-1)&vary) {
        U u=z|fixed;if(m(f.f(u),f.f(u+f.g))==t) oracle.push_back(u);
        if(!z) break;
    }
    std::sort(stats.hits.begin(),stats.hits.end());std::sort(oracle.begin(),oracle.end());
    if(stats.hits!=oracle) throw std::runtime_error("solution lists disagree");
    std::cout<<n<<','<<mode<<','<<family<<','<<span<<','<<k<<','<<ell<<','<<r<<','<<isplant<<','<<stats.points<<','<<stats.records<<','<<stats.probes<<','<<stats.checks<<','<<stats.component_checks<<','<<oracle.size()<<'\n';
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
