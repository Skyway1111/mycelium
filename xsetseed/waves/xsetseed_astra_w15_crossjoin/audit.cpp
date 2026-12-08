#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#ifdef __BMI2__
#include <immintrin.h>
#endif

using U = uint64_t;
using Words = std::vector<U>;
using Pair = std::pair<U,U>;
using Answer = std::set<U>;
static U mask(int n) { return n == 64 ? ~U(0) : (U(1) << n) - 1; }
static U deposit(U x, U m) {
#ifdef __BMI2__
    return _pdep_u64(x, m);
#else
    U y = 0;
    for (; m; m &= m-1, x >>= 1) if (x & 1) y |= m & -m;
    return y;
#endif
}
static U invert_odd(U x) { U v=1; for(int i=0;i<6;++i) v*=2-x*v; return v; }
static U undo(U x,int s) { for(int t=s;t<64;t*=2) x ^= x>>t; return x; }
static U distance(U x,U m) { x &= m; return std::min(x,(-x)&m); }
static Words assignments(U base, U free) {
    Words v(U(1)<<std::popcount(free));
    for(U i=0;i<v.size();++i) v[i]=(base & ~free)|deposit(i,free);
    return v;
}
struct Mixer {
    int n,a,b;
    U m,K,D,I,J,G,W;
    Mixer(int n,U first,U second,U stride): n(n),a((30*n+32)/64),b((27*n+32)/64),
        m(mask(n)),K(first|1),D(second|1),I(invert_odd(K)),J(invert_odd(D)),G(stride&m),
        W(2*mask(n-a)) {}
    U forward(U u) const { u &= m; U y=((u^(u>>a))*K)&m; return ((y^(y>>b))*D)&m; }
    U phase(U x) const { return (I*undo((J*x)&m,b))&m; }
    U inverse(U x) const { return undo(phase(x),a); }
};
struct Perm {
    std::vector<int> p;
    std::array<std::array<U,256>,8> tab{};
    explicit Perm(std::vector<int> v):p(std::move(v)){
        for(int j=0;j<int(p.size());++j) for(int z=0;z<256;++z)
            if((z>>(j%8))&1) tab[j/8][z] |= U(1)<<p[j];
    }
    U operator()(U x) const {
        U y=0; for(unsigned i=0;i<(p.size()+7)/8;++i) y|=tab[i][(x>>(8*i))&255];
        return y;
    }
};
static Perm family(int n,int p,int r) {
    std::vector<int> v(n), other;
    for(int j=0;j<n;++j) {
        if(j>=p-r && j<p) v[j]=2*p-r-1-j;
        else other.push_back(j);
    }
    for(size_t j=0;j<other.size();++j) v[other[j]]=other[other.size()-1-j];
    return Perm(v);
}
static Answer brute(const Mixer& f,const Perm& pi,U t,U seed,U free) {
    Answer out;
    for(U i=0;i<(U(1)<<std::popcount(free));++i) {
        U u=(seed&~free)|deposit(i,free);
        if((f.forward(u)^pi(f.forward(u+f.G)))==t) out.insert(u);
    }
    return out;
}
struct Band { int start,len; bool a; };
struct Record { U raw,L,H; };
static std::vector<Record> split_list(const Mixer& f,const std::vector<Band>& bands,
                                      bool side,U t,U seed,U free,U owner) {
    std::vector<Record> out;
    for(U x:assignments(seed&owner,free&owner)){
        U next=0; bool legal=true;
        for(size_t j=0;j<bands.size();++j){
            auto [pos,len,a]=bands[j]; if(a!=side) continue;
            U h=mask(len), ci=j ? (t>>(j-1))&1 : 0;
            U sum=((x>>pos)&h)+((f.G>>pos)&h)+ci;
            if(j+1<bands.size() && (sum>>len)!=((t>>j)&1)){legal=false;break;}
            next|=(sum&h)<<pos;
        }
        if(legal) out.push_back({x,(x^(x>>f.a))*f.K,(next^(next>>f.a))*f.K});
    }
    return out;
}
static Answer mixed(const Mixer& f,const Perm& pi,U t,int p,int d,U seed,U free,U& visits) {
    U lo=mask(p), own=0;
    std::vector<Band> bands;
    for(int j=0;j<f.n;++j){
        bool a=j%f.a>=d && j%f.a<p;
        if(a) own|=U(1)<<j;
        if(!j||bands.back().a!=a) bands.push_back({j,0,a});
        ++bands.back().len;
    }
    U observed=pi(lo)&lo;
    std::vector<Pair> allowed;
    for(U h=0;h<=lo;++h) for(U l:assignments((t^pi(h))&observed,lo^observed))
        allowed.emplace_back((f.J*l)&lo,(f.J*h)&lo);
    auto key=[=](U l,U h,U u,U v){return (((l<<p|h)<<p|u)<<p)|v;};
    Answer ans;
    for(U tr=0;tr<(U(1)<<(bands.size()-1));++tr){
        auto A=split_list(f,bands,true,tr,seed,free,own);
        if(A.empty()) continue;
        auto B=split_list(f,bands,false,tr,seed,free,f.m^own);
        std::unordered_map<U,Words> table;
        std::set<Pair> digits;
        for(auto [u,l,h]:B){
            table[key(l&lo,h&lo,(l>>f.b)&lo,(h>>f.b)&lo)].push_back(u);
            digits.emplace(l&lo,h&lo);
        }
        for(auto [u,l,h]:A) for(auto [bl,bh]:digits) for(auto [wl,wh]:allowed){
            U dl=((l+bl)^wl)-(l>>f.b), dh=((h+bh)^wh)-(h>>f.b);
            for(U c=0;c<4;++c){
                auto it=table.find(key(bl,bh,(dl-(c&1))&lo,(dh-(c>>1))&lo));
                if(it==table.end()) continue;
                for(U ub:it->second){
                    ++visits; U z=u|ub, fl=f.forward(z), fh=f.forward(z+f.G);
                    if((fl^pi(fh))==t && ((fl*f.J)&lo)==wl && ((fh*f.J)&lo)==wh) {
                        U yl=(z^(z>>f.a))*f.K;
                        U z2=(z+f.G)&f.m, yh=(z2^(z2>>f.a))*f.K;
                        U cl=((l&mask(f.b))+((yl-l)&mask(f.b)))>>f.b;
                        U ch=((h&mask(f.b))+((yh-h)&mask(f.b)))>>f.b;
                        if(c==cl+2*ch && !ans.insert(z).second) throw std::logic_error("duplicate mixed seed");
                    }
                }
            }
        }
    }
    return ans;
}
// Exact progression address sets at small precision. The native slice enumerates digit
// displacements directly. Projection records are built once per affine product component.
struct Profile {U base,delta; U lowtag;};
static Answer projected(const Mixer& f,const Perm& pi,U t,int wl,int wh,U start,U free,U& pairs) {
    int w=std::max(wl,wh), D=f.n-w, d=std::max(0,std::min(2,f.n-w-2*f.b));
    U mm=mask(D), lm=mask(f.n-wl), hm=mask(f.n-wh), erased=0;
    std::vector<std::pair<int,int>> rays;
    for(int j=1;j<=2;++j){
        int lo=std::max(0,D-j*f.b),hi=std::max(0,f.n-j*f.b);
        if(hi>lo) { erased|=mask(hi-lo)<<lo; rays.push_back({lo,hi-lo}); }
    }
    U A=0,B=0,Z=0,C=0;
    for(int j=0;j<f.n;++j) if((free>>j)&1){
        bool l=pi.p[j]<f.n-wl, h=j<f.n-wh;
        (l ? (h? C:A) : (h?B:Z))|=U(1)<<j;
    }
    auto make=[&](U raw,U low){
        U y=undo((f.J*(raw&low))&low,f.b);
        return Profile{raw,((y&mm&~erased)*f.I)&mm,(y*f.I)&mask(d)};
    };
    std::set<Pair> tag;
    for(U u=0;u<=mask(d);++u) for(U v=0;v<=mask(d);++v) for(U c=0;c<2;++c)
        tag.emplace(u^v,((u+f.G)^((v+(f.G>>f.a)+c)))&mask(d));
    Words shifts{0};
    for(auto [pos,len]:rays) {
        Words s;
        for(U z:shifts) for(int i=-int(mask(len));i<=int(mask(len));++i)
            s.push_back((z+U(int64_t(i))*(f.I<<pos))&mm);
        shifts=std::move(s);
    }
    std::sort(shifts.begin(),shifts.end());
    shifts.erase(std::unique(shifts.begin(),shifts.end()),shifts.end());
    std::vector<bool> coarse;
    if(D<=24){
        coarse.resize(U(1)<<D);
        for(U z:shifts) for(int e=-int(f.W);e<=int(f.W);++e) coarse[(z+e)&mm]=true;
    }
    auto good=[&](U z){
        if(!coarse.empty()) return bool(coarse[z]);
        auto it=std::lower_bound(shifts.begin(),shifts.end(),z);
        U right=it==shifts.end()?shifts.front():*it;
        U left=it==shifts.begin()?shifts.back():*(it-1);
        return std::min(distance(z-right,mm),distance(z-left,mm))<=f.W;
    };
    auto as=assignments(0,A), bs=assignments(0,B), zs=assignments(0,Z);
    Answer out;
    for(U c=0;c<(U(1)<<std::popcount(C));++c){
        U y0=(start&~free)|deposit(c,C), x0=t^pi(y0);
        std::vector<Profile> L,H;
        for(U a:as) L.push_back(make(x0^pi(a),lm));
        for(U b:bs) H.push_back(make(y0^b,hm));
        for(size_t i=0;i<L.size();++i) for(size_t j=0;j<H.size();++j){
            if(!tag.contains({L[i].lowtag,H[j].lowtag})||
               !good((H[j].delta-L[i].delta-f.G)&mm)) continue;
            ++pairs;
            for(U high:zs){
                U y=y0|as[i]|bs[j]|high, x=t^pi(y), u=f.inverse(x);
                if(f.forward(u+f.G)==y && !out.insert(u).second) throw std::logic_error("duplicate projected seed");
            }
        }
    }
    return out;
}
// This audit walks the entire observation fiber, using the true exterior anchor to
// check the projection filters independently of the output-sensitive traversal.
static Answer chart_scan(const Mixer& f,const Perm& pi,U t,bool thick,U& proposals) {
    int h=f.n-2*f.b,g=std::max(1,(14*f.n+32)/64), ell=std::max(1,(f.a-g)/4);
    int span=ell+g, spill=std::max(0,h+span-f.b);
    U centers=0, rawmask=0;
    std::vector<std::pair<U,int>> rays;
    if(thick){
        rawmask=(mask(ell)<<h)|(mask(ell)<<(h+f.b));
        centers=(mask(span)<<h)|mask(spill);
        int r=int(mask(g));
        rays={{f.I<<h,int(mask(span))},{f.I,int(mask(spill))},
              {(f.I*U(r))<<(h+f.b),4*int(mask(ell))},{f.I<<(h+f.b),4}};
    }else{
        int pos=std::max(1,f.n/6);
        rawmask=centers=(U(3)<<pos)|(U(3)<<(pos+f.b));
        rays={{f.I<<pos,3},{f.I<<(pos+f.b),3}};
    }
    U step=U(1)<<(f.n-f.a), q=U(1)<<f.a;
    std::vector<bool> seen(q); seen[0]=true;
    for(auto [coef,rad]:rays){
        std::vector<bool> lk(q), next(q);
        for(int i=-rad;i<=rad;++i) lk[((coef*U(int64_t(i)))&f.m)/step]=true;
        for(U i=0;i<q;++i) if(lk[i]) for(U j=0;j<q;++j) if(seen[j]) next[(i+j)&(q-1)]=true;
        seen.swap(next);
    }
    std::vector<bool> accept(q);
    for(U i=0;i<q;++i) if(seen[i])
        for(int j=-int((f.W+step-1)/step)-1;j<=int(rays.size()+(f.W+step-1)/step)+1;++j)
            accept[(i+j)&(q-1)]=true;
    auto anchor=[&](U x){
        U y=undo((f.J*x)&f.m,f.b);
        if(!thick) return y&~centers;
        U top=~mask(h+f.b)&f.m;
        return (y&~(top|centers))|((f.J*(x&~rawmask))&top);
    };
    Answer ans;
    for(U y=0;y<=f.m;++y){
        U x=t^pi(y);
        if(!accept[((f.I*(anchor(y)-anchor(x))-f.G)&f.m)/step]) continue;
        ++proposals;
        U u=f.inverse(x);
        if(f.forward(u+f.G)==y) ans.insert(u);
    }
    return ans;
}
static void augmented(int n) {
    int a=(30*n+32)/64,b=(27*n+32)/64;
    int p=std::max(0,std::min({std::max(1,(2*n+32)/64),a-b,n-a-b,n-2*b-1}));
    int d=std::min(2,n-2*b-1), q=b+p;
    std::mt19937_64 rng(150150+n);
    U k1=rng(),k2=rng(),stride=n==64?(U(1)<<63):rng();
    Mixer f(n,k1,k2,stride);
    U ps=mask(p),ds=mask(d), size=U(1)<<(p+d);
    std::set<Pair> relation;
    auto add=[&](U l,U h){
        auto tag=[&](U v){
            U y=f.K*v;
            return (((y^(y>>b))*f.D)&ps)|((v&ds)<<p);
        };
        relation.emplace(tag(l),tag(h));
    };
    if(n==64){
        for(U i=0;i<size;++i) relation.emplace(i,i);
    }else{
        auto walk=[&](auto& rec,int bit,int states,U l,U h)->void {
            if(bit==q){add(l,h);return;}
            int g=(f.G>>bit)&1, z=(f.G>>(a+bit))&1;
            std::array<int,4> next{};
            for(int c=0;c<4;++c) if((states>>c)&1)
                for(int u=0;u<2;++u) for(int v=0;v<2;++v){
                    int u1=u+g+(c&1),v1=v+z+(c>>1);
                    int key=(u^v)|(((u1^v1)&1)<<1);
                    next[key]|=1<<((u1>>1)+2*(v1>>1));
                }
            for(int i=0;i<4;++i) if(next[i])
                rec(rec,bit+1,next[i],l|(U(i&1)<<bit),h|(U(i>>1)<<bit));
        };
        walk(walk,0,5,0,0);
        if(q<=8){
            std::set<Pair> independent;
            relation.swap(independent);
            for(U u=0;u<=mask(q);++u) for(U v=0;v<=mask(q);++v)
                for(U c:{0,1}) add(u^v,((u+f.G)^(v+(f.G>>a)+c))&mask(q));
            if(relation!=independent) throw std::logic_error("prefix automaton");
        }
    }
    std::map<Pair,Answer> table;
    for(auto [l,h]:relation) table[{h,(l^h)&ps}].insert(l);
    U counted=0;
    for(U t=0;t<=ps;++t) for(U h=0;h<size;++h) counted+=table[{h,t}].size();
    if(counted!=relation.size()) throw std::logic_error("syndrome fanout");
    for(int i=0;i<4096;++i){
        U u=rng()&f.m,v=(u+f.G)&f.m;
        U l=(f.forward(u)&ps)|(((u^(u>>a))&ds)<<p);
        U h=(f.forward(v)&ps)|(((v^(v>>a))&ds)<<p);
        if(!table[{h,(l^h)&ps}].contains(l)) throw std::logic_error("augmented guard");
    }
    std::cout<<n<<','<<p<<','<<d<<','<<relation.size()<<','<<4096<<'\n';
}
int main(int argc,char** argv){
    if(argc>1 && std::string(argv[1])=="prefix"){
        std::cout<<"n,p,d,tag_pairs,physical_checks\n";
        for(int n=12;n<=24;++n) augmented(n);
        augmented(64); return 0;
    }
    int first=argc>1?std::atoi(argv[1]):12, last=argc>2?std::atoi(argv[2]):24;
    std::cout<<"n,case,reference_words,answers,mixed_candidates,projected_bases,chart_candidates\n";
    for(int n=first;n<=last;++n){
        if(n>24 && n!=64) continue;
        std::mt19937_64 rng(0x15a1234+n);
        for(int test=0;test<3;++test){
            bool native=n==64;
            int p=native?8:(16*n+32)/64, r=native?6:(8*n+32)/64;
            auto pi=family(n,p,r); U i=rng()|1,j=rng()|1;
            if(test==1){int b=(27*n+32)/64; i=(1+(U(1)<<b))*((rng()&mask((24*n+32)/64))|1);}
            if(test==2){int b=(27*n+32)/64; j=((1+(U(1)<<b))*mask(std::max(1,(14*n+32)/64))) | ((rng()&mask(n-2*b))<<(2*b));}
            if(test==0){int b=(27*n+32)/64; U sparse=(U(1)<<b)-3; j=(n%2)?sparse:invert_odd(sparse);}
            Mixer f(n,invert_odd(i),invert_odd(j),test==0?0x9e3779b97f4a7c15ULL:rng());
            U seed=rng()&f.m, y=f.forward(seed+f.G),t=f.forward(seed)^pi(y);
            if(test==2)t^=1;
            int wl=native?9:std::max(1,(9*n+32)/64),wh=native?10:std::max(1,(10*n+32)/64);
            if(test==1)std::swap(wl,wh);
            int d=native?4:std::min(p-1,n-2*f.a);
            U sf=f.m, yf=f.m;
            if(native){
                sf=mask(4)|(mask(4)<<f.a)|(mask(3)<<(2*f.a))|(U(1)<<5)|(U(1)<<(f.a+4))|(mask(3)<<18);
                yf=(mask(7)<<57)|mask(7)|(mask(2)<<31);
            }
            auto ref=brute(f,pi,t,seed,sf); U visits=0,pairs=0;
            auto m=mixed(f,pi,t,p,d,seed,sf,visits);
            if(m!=ref) throw std::logic_error("mixed answer mismatch");
            auto h=projected(f,pi,t,wl,wh,y,yf,pairs);
            Answer href;
            if(native){
                for(U yy:assignments(y,yf)){
                    U u=f.inverse(t^pi(yy));
                    if(f.forward(u+f.G)==yy) href.insert(u);
                }
            }else href=ref;
            if(h!=href) throw std::logic_error("projected answer mismatch");
            U charts=0;
            if(!native && test!=1 && chart_scan(f,pi,t,test==2,charts)!=ref) throw std::logic_error("chart answer mismatch");
            std::cout<<n<<','<<test<<','<<(U(1)<<std::popcount(sf))<<','<<ref.size()<<','<<visits<<','<<pairs<<','<<charts<<std::endl;
        }
    }
}
