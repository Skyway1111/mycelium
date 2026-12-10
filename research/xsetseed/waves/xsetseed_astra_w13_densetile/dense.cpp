// Exact asymmetric forward and inverse reporters. All unsigned word arithmetic wraps.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using U = std::uint64_t;
using D = __uint128_t;
using Pair = std::array<U,2>;
using Words = std::vector<U>;
static U mask(int n) { return n==64 ? ~U(0) : (U(1)<<n)-1; }
static D pack(Pair x) { return D(x[0]) | (D(x[1])<<64); }
static Pair unpack(D x) { return {U(x),U(x>>64)}; }
static U inverse(U x) {
    U y=1;
    for(int i=0;i<6;i++) y*=2-x*y;
    return y;
}
static U unshift(U x,int s) {
    for(int j=s;j<64;j*=2) x^=x>>j;
    return x;
}
template<class F> static void subsets(U bits,F visit) {
    U v=bits;
    for(;;) {visit(v); if(!v) break; v=(v-1)&bits;}
}
template<class F> static void affine(const std::vector<D>& axes,D origin,F visit) {
    auto walk=[&](auto&& self,int i,D x)->void {
        if(i==0) {visit(x); return;}
        self(self,i-1,x);
        self(self,i-1,x^axes[i-1]);
    };
    walk(walk,int(axes.size()),origin);
}
struct Elim {
    std::array<U,64> piv{};
    std::array<D,64> labels{};
    std::vector<D> kernel;
    int rank=0;
    void add(U x,D v) {
        while(x) {
            int j=std::bit_width(x)-1;
            if(!piv[j]) {piv[j]=x; labels[j]=v; ++rank; return;}
            x^=piv[j]; v^=labels[j];
        }
        kernel.push_back(v);
    }
    U reduce(U x) const {
        for(int i=63;i>=0;--i) if((x>>i)&1) x^=piv[i];
        return x;
    }
    D solve(U x) const {
        D v=0;
        while(x) {
            int i=std::bit_width(x)-1;
            if(!piv[i]) throw std::runtime_error("unreachable syndrome");
            x^=piv[i]; v^=labels[i];
        }
        return v;
    }
};
struct Instance {
    int n,a,b;
    U k1,k2,g,target,w,I,J,W;
    std::array<std::array<U,64>,2> col{};
    U lut[2][8][256]{};
    Elim all;
    Instance() {
        if(!(std::cin>>n>>k1>>k2>>g>>target) || n<12 || n>64 || !(k1&k2&1))
            throw std::runtime_error("invalid width or multipliers");
        a=(30*n+32)/64; b=(27*n+32)/64; w=mask(n); W=2*mask(n-a);
        k1&=w; k2&=w; g&=w; I=inverse(k1); J=inverse(k2);
        for(int i=0;i<n;i++) for(int s=0;s<2;s++) {
            U row;
            if(!(std::cin>>row) || (row&~w)) throw std::runtime_error("invalid matrix row");
            while(row) {col[s][std::countr_zero(row)]|=U(1)<<i; row&=row-1;}
        }
        for(int s=0;s<2;s++) {
            for(int i=0;i<n;i++) all.add(col[s][i],D(1)<<(64*s+i));
            for(int j=0;j<8;j++) for(unsigned i=1;i<256;i++)
                lut[s][j][i]=lut[s][j][i&(i-1)]^col[s][8*j+std::countr_zero(i)];
        }
        if(all.rank!=n || (target&~w)) throw std::runtime_error("invalid rank or target");
    }
    U f(U x) const {
        x&=w; U y=k1*(x^(x>>a))&w;
        return k2*(y^(y>>b))&w;
    }
    U phase(U x) const {return I*unshift(J*x&w,b)&w;}
    U syndrome(U x,U y) const {
        U t=0;
        for(int i=0;8*i<n;i++) {t^=lut[0][i][x&255]^lut[1][i][y&255]; x>>=8; y>>=8;}
        return t;
    }
    bool close(U l,U h) const {U e=(h-l-g)&w; return std::min(e,(-e)&w)<=W;}
};
struct Count {
    U bases=0,entries=0,queries=0,visits=0,raw=0,graph=0,oracle=0,oracle_raw=0;
    int rank=0;
    Words seeds;
    bool audit;
    explicit Count(bool check):audit(check){}
    void emit(U u) {if(audit) seeds.push_back(u); else std::cout<<u<<'\n';}
    void check(Words want) {
        std::sort(want.begin(),want.end()); std::sort(seeds.begin(),seeds.end());
        if(want!=seeds) throw std::runtime_error("different seed sets or repeated seed");
    }
    void report() const {
        std::cout<<"{\"rank\":"<<rank<<",\"bases\":"<<bases<<",\"entries\":"<<entries
          <<",\"queries\":"<<queries<<",\"visits\":"<<visits<<",\"raw\":"<<raw
          <<",\"graph\":"<<graph<<",\"oracle\":"<<oracle<<",\"oracle_raw\":"<<oracle_raw
          <<",\"seeds\":"<<seeds.size()<<"}\n";
    }
};
static void forward_oracle(const Instance& f,Count& c,U vary,U fixed) {
    Words want;
    subsets(vary,[&](U x){
        U u=fixed|x; ++c.oracle;
        if(f.syndrome(f.f(u),f.f(u+f.g))==f.target) want.push_back(u);
    });
    c.check(std::move(want));
}
struct Band {int pos,len,owner;};
struct Part {U seed,l,h;};
static std::vector<Part> parts(const Instance& f,const std::vector<Band>& bands,
                               int side,int trace,U vary,U fixed) {
    U owned=0;
    for(auto b:bands) if(b.owner==side) owned|=mask(b.len)<<b.pos;
    std::vector<Part> out;
    subsets(owned&vary,[&](U v){
        U u=v|(owned&fixed),h=0;
        for(size_t i=0;i<bands.size();i++) {
            auto b=bands[i]; if(b.owner!=side) continue;
            U m=mask(b.len);
            D sum=D((u>>b.pos)&m)+((f.g>>b.pos)&m)+(i?((trace>>(i-1))&1):0);
            if(i+1<bands.size() && int(sum>>b.len)!=((trace>>i)&1)) return;
            h|=(U(sum)&m)<<b.pos;
        }
        out.push_back({u,f.k1*(u^(u>>f.a))&f.w,f.k1*(h^(h>>f.a))&f.w});
    });
    return out;
}
static void forward(const Instance& f,Count& c) {
    int pL,pH,cut; U vary,fixed;
    std::cin>>pL>>pH>>cut>>vary>>fixed;
    if(pL<0 || pH<0 || std::max(pL,pH)>std::min(f.b,f.n-f.b) || cut<0 || cut>f.a ||
        ((vary|fixed)&~f.w) || (vary&fixed)) throw std::runtime_error("invalid forward cuts");
    std::array<int,2> p{pL,pH}; Pair digit{mask(pL),mask(pH)};
    Elim other,low;
    for(int s=0;s<2;s++) for(int i=p[s];i<f.n;i++) other.add(f.col[s][i],0);
    c.rank=f.n-other.rank;
    for(int s=0;s<2;s++) for(int i=0;i<p[s];i++) low.add(other.reduce(f.col[s][i]),D(1)<<(64*s+i));
    std::vector<Pair> allowed;
    affine(low.kernel,low.solve(other.reduce(f.target)),[&](D x){
        auto z=unpack(x); allowed.push_back({(f.J*z[0])&digit[0],(f.J*z[1])&digit[1]});
    });
    std::vector<Band> bands;
    for(int i=0;i<f.n;i++) {
        int side=(i%f.a)>=cut;
        if(bands.empty()||bands.back().owner!=side) bands.push_back({i,0,side});
        ++bands.back().len;
    }
    auto key=[&](U l0,U lb,U h0,U hb){
        return D(l0)|(D(lb)<<pL)|(D(h0)<<(2*pL))|(D(hb)<<(2*pL+pH));
    };
    for(int trace=0;trace<(1<<(bands.size()-1));trace++) {
        auto a=parts(f,bands,0,trace,vary,fixed);
        if(a.empty()) continue;
        auto b=parts(f,bands,1,trace,vary,fixed);
        if(b.empty()) continue;
        c.entries+=a.size()+b.size();
        std::map<D,std::vector<Part>> buckets;
        for(auto y:b) buckets[key(y.l&digit[0],(y.l>>f.b)&digit[0],y.h&digit[1],(y.h>>f.b)&digit[1])].push_back(y);
        U step=U(1)<<cut,below=mask(f.b);
        for(auto x:a) for(auto z:allowed)
        for(U l0=0;l0<=digit[0];l0+=step) for(U h0=0;h0<=digit[1];h0+=step)
        for(unsigned carries=0;carries<4;carries++) {
            U lb=((((x.l+l0)&digit[0])^z[0])-(x.l>>f.b)-(carries&1))&digit[0];
            U hb=((((x.h+h0)&digit[1])^z[1])-(x.h>>f.b)-(carries>>1))&digit[1];
            ++c.queries; auto it=buckets.find(key(l0,lb,h0,hb)); if(it==buckets.end()) continue;
            for(auto y:it->second) {
                ++c.visits;
                if((((x.l&below)+(y.l&below))>>f.b)!=(carries&1) ||
                   (((x.h&below)+(y.h&below))>>f.b)!=(carries>>1)) continue;
                ++c.graph; U u=x.seed|y.seed;
                if(f.syndrome(f.f(u),f.f(u+f.g))==f.target) c.emit(u);
            }
        }
    }
    if(c.audit) forward_oracle(f,c,vary,fixed);
}
struct Digit {int i,first,second; U a,b;};
struct Term {U sum; std::uint32_t x,y;};
template<class F> static void terms(const std::vector<Digit>& ds,int j,Term t,F emit) {
    if(j==int(ds.size())) {emit(t); return;}
    const auto& d=ds[j]; auto bit=std::uint32_t(1)<<d.i;
    terms(ds,j+1,t,emit);
    terms(ds,j+1,{t.sum+d.a,t.x|bit,t.y},emit);
    if(d.second<0) return;
    if(d.first!=d.second) terms(ds,j+1,{t.sum+d.b,t.x,t.y|bit},emit);
    terms(ds,j+1,{t.sum+d.a+d.b,t.x|bit,t.y|bit},emit);
}
static std::vector<D> projected(const std::vector<D>& kernel,D low) {
    std::array<D,128> piv{}; std::vector<D> axes;
    for(D v:kernel) {
        v&=low;
        while(v) {
            int i=U(v>>64) ? 63+std::bit_width(U(v>>64)) : std::bit_width(U(v))-1;
            if(!piv[i]) {piv[i]=v; axes.push_back(v); break;}
            v^=piv[i];
        }
    }
    return axes;
}
static void high(const Instance& f,Count& c) {
    int dL,dH,slice; U compiled; Pair chosen;
    std::cin>>dL>>dH>>compiled>>slice>>chosen[0]>>chosen[1];
    int width=std::max(dL,dH),off=f.n-width;
    if(std::min(dL,dH)<0||!width||width>f.b||(compiled&~mask(width))) throw std::runtime_error("invalid high cuts");
    Pair low{mask(f.n-dL),mask(f.n-dH)};
    Pair active{mask(width)^mask(width-dL),mask(width)^mask(width-dH)};
    Elim top;
    for(int s=0;s<2;s++) for(int i=f.n-(s?dH:dL);i<f.n;i++) top.add(f.col[s][i],D(1)<<(64*s+i));
    c.rank=top.rank;
    std::map<std::string,std::vector<Term>> tables;
    auto base=[&](D lowpair) {
        ++c.bases; auto raw=unpack(lowpair);
        Pair w{f.J*raw[0]&low[0],f.J*raw[1]&low[1]},y{unshift(w[0],f.b),unshift(w[1],f.b)};
        U baseline=f.I*(y[1]-unshift(w[0]|(active[0]<<off),f.b))-f.g;
        U swap=0,equal=0; std::string profile;
        std::vector<Digit> store,query;
        for(int i=0;i<width;i++) {
            int j=off+i; U bit=U(1)<<i,spread=unshift(U(1)<<j,f.b);
            int ty[2]={-1,-1}; U add[2]{};
            for(int s=0;s<2;s++) if(active[s]&bit) {
                ty[s]=int((y[s]>>(j-f.b))&1);
                if(j>=2*f.b) ty[s]|=int((y[s]>>(j-2*f.b))&1)<<1;
                add[s]=f.I*((y[s]^spread)-y[s]);
            }
            if(ty[0]<0 || (ty[1]>=0&&ty[0]>ty[1])) {
                std::swap(ty[0],ty[1]);std::swap(add[0],add[1]);swap|=bit;
            }
            if(ty[0]==ty[1]) equal|=bit;
            Digit digit{i,ty[0],ty[1],add[0],add[1]};
            if(compiled&bit) {store.push_back(digit);profile.push_back(char(5*ty[0]+ty[1]+1));}
            else query.push_back(digit);
        }
        auto [table,fresh]=tables.try_emplace(profile);
        auto& list=table->second;
        if(fresh) {
            terms(store,0,{0,0,0},[&](Term t){t.sum&=f.w;list.push_back(t);});
            std::sort(list.begin(),list.end(),[](auto x,auto y){return x.sum<y.sum;}); c.entries+=list.size();
        }
        std::vector<Pair> actual;
        terms(query,0,{0,0,0},[&](Term q){
            ++c.queries; U center=(-baseline-q.sum)&f.w,lo=(center-f.W)&f.w,hi=(center+f.W)&f.w;
            auto range=[&](U start,U end) {
                auto it=std::lower_bound(list.begin(),list.end(),start,[](Term t,U v){return t.sum<v;});
                for(;it!=list.end()&&it->sum<=end;++it) {
                    ++c.visits; U x=it->x|q.x,z=it->y|q.y;
                    subsets((x^z)&equal,[&](U flip){
                        ++c.raw;
                        U sl=((x&~swap)|(z&swap))^flip,sh=((z&~swap)|(x&swap))^flip;
                        U l=f.k2*(w[0]|((sl^active[0])<<off))&f.w,h=f.k2*(w[1]|(sh<<off))&f.w;
                        if(c.audit&&slice) actual.push_back({l,h});
                        if(f.syndrome(l,h)!=f.target) return;
                        ++c.graph; U u=unshift(f.phase(l),f.a);
                        if(f.f(u+f.g)==h) c.emit(u);
                    });
                }
            };
            if(lo<=hi) range(lo,hi); else {range(lo,f.w);range(0,hi);}
        });
        if(c.audit&&slice) {
            std::vector<Pair> want; Words physical;
            std::array<std::vector<std::pair<U,U>>,2> sides;
            for(int s=0;s<2;s++) for(U t=0;t<=mask(s?dH:dL);t++) {
                int d=s?dH:dL; U x=d ? raw[s]|(t<<(f.n-d)) : raw[s]; sides[s].push_back({x,f.phase(x)});
            }
            for(auto [l,vl]:sides[0]) for(auto [h,vh]:sides[1]) {
                ++c.oracle_raw; if(f.close(vl,vh)) want.push_back({l,h});
                if(f.syndrome(l,h)!=f.target) continue;
                ++c.oracle; U u=(unshift(vh,f.a)-f.g)&f.w;
                if(f.f(u)==l) physical.push_back(u);
            }
            std::sort(want.begin(),want.end());std::sort(actual.begin(),actual.end());
            if(want!=actual) throw std::runtime_error("asymmetric raw intervals differ");
            c.check(std::move(physical));
        }
    };
    if(slice) base(pack(chosen)&pack(low));
    else {
        auto axes=projected(f.all.kernel,pack(low));
        if(int(axes.size())!=f.n-dL-dH+top.rank) throw std::runtime_error("projected rank");
        affine(axes,f.all.solve(f.target)&pack(low),base);
        if(c.audit) forward_oracle(f,c,f.w,0);
    }
}
static void tile(const Instance& f) {
    int k; Pair origin; std::cin>>k>>origin[0]>>origin[1];
    if(k<1 || k>14) throw std::runtime_error("invalid tile width");
    std::array<std::vector<D>,2> axis;
    for(auto& side:axis) for(int i=0;i<k;i++) {Pair z;std::cin>>z[0]>>z[1];side.push_back(pack(z));}
    std::vector<D> left,right;
    affine(axis[0],pack(origin),[&](D x){left.push_back(x);});
    affine(axis[1],0,[&](D x){right.push_back(x);});
    U interval=0,seeds=0,first=0;
    for(size_t p=0;p<left.size();p++) for(size_t q=0;q<right.size();q++) {
        auto [l,h]=unpack(left[p]^right[q]);
        if(f.close(f.phase(l),f.phase(h))) {++interval;first=U(p)*right.size()+q;}
        U u=(unshift(f.phase(h),f.a)-f.g)&f.w;
        if(f.f(u)==l) ++seeds;
    }
    std::cout<<"{\"pairs\":"<<left.size()*right.size()<<",\"interval\":"<<interval
             <<",\"seeds\":"<<seeds<<",\"last_hit\":"<<first<<"}\n";
}
#include "affine_tile.hpp"
int main(int argc,char** argv) try {
    if(argc<2) return 2;
    Instance f;
    std::string mode=argv[1]; Count c(argc>2&&std::string(argv[2])=="audit");
    if(mode=="tile") {tile(f);return 0;}
    if(mode=="aligned") {aligned(f,c.audit);return 0;}
    if(mode=="forward") forward(f,c);
    else if(mode=="high") high(f,c);
    else return 2;
    if(!std::cin) throw std::runtime_error("incomplete input");
    if(c.audit) c.report();
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
