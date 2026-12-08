#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main previous_atlas_main
#include "../xsetseed_astra_w12_affinesplit/audit.cpp"
#undef main
#pragma GCC diagnostic pop
#include <unordered_map>

struct Run { int lo,size; };
static std::vector<Run> runs(U maskword) {
    std::vector<Run> list;
    while(maskword){int lo=std::countr_zero(maskword),w=std::countr_one(maskword>>lo);
        list.push_back({lo,w});maskword^=mask(w)<<lo;}
    return list;
}
struct WordGrid {
    using Key=std::vector<U>;
    int n;
    struct Axis { U q,bound,binmask;int shift; };
    std::vector<Axis> axes;
    explicit WordGrid(int bits):n(bits){}
    void add(U q,U bound){
        if(bound>=(1ull<<(n-1)))return;
        int shift=std::bit_width(bound?bound-1:0);
        axes.push_back({q,bound,mask(n-shift),shift});
    }
    Key key(U v) const {
        Key out;out.reserve(axes.size());
        for(auto ax:axes)out.push_back(((v*ax.q)&mask(n))>>ax.shift);
        return out;
    }
    bool passes(U d) const {
        for(auto ax:axes){U v=d*ax.q&mask(n);if(std::min(v,(-v)&mask(n))>ax.bound)return false;}
        return true;
    }
    template<class F> void neighbors(const Key& base,F use) const {
        Key v=base;
        auto visit=[&](auto&& self,size_t i)->void{
            if(i==v.size()){use(v);return;}
            U m=axes[i].binmask;v[i]=base[i];self(self,i+1);
            v[i]=(base[i]+1)&m;self(self,i+1);
            if(m>1){v[i]=(base[i]-1)&m;self(self,i+1);}
        };
        visit(visit,0);
    }
};
using SInt = int64_t;
static U band(int i,int w) { return w?mask(w)<<i:0; }
static U closure(U w,int shift) {
    U out=0;
    for (;w;w>>=shift) out|=w;
    return out;
}
struct Config {
    const Mixer& f;
    std::string mode;
    int top,start,ell,L,capbits;
    SInt den,c,r;
    U holes, erased;
    std::vector<std::pair<int,SInt>> taps;
    std::vector<U> preGuesses;
    std::vector<Run> exterior;
    bool hull;
    Config(const Mixer& f,std::string mode,bool hull):f(f),mode(mode),hull(hull) {
        int nt;std::cin>>top>>start>>ell>>L>>den>>c>>r>>holes>>nt;
        for(int j=0;j<nt;++j){int s;SInt h;std::cin>>s>>h;taps.emplace_back(s,h);}
        int n=f.w.n;
        capbits=n-top;
        U pre=band(capbits,top);
        if(mode=="scalar") pre|=band(start,L);
        else if(mode=="phase") pre=holes;
        erased=closure(pre,f.w.b);
        if (mode!="phase") return;
        int p=capbits-start;
        U qmask=mask(p), local=(holes>>start)&qmask, ext=qmask^local, cross=0;
        for(auto [s,h]:taps) if(h&&s<p) cross|=local&(ext>>s);
        for(U x=cross;;x=(x-1)&cross){preGuesses.push_back(x);if(!x)break;}
        exterior=runs(ext);
    }
    U pack(U x) const {return gather(x,f.w.m^holes)|(gather(x,holes)<<(f.w.n-std::popcount(holes)));}
    U unpack(U x) const {int k=std::popcount(holes);return subset(x,f.w.m^holes)|subset(x>>(f.w.n-k),holes);}
    Words scalar(U x) const {
        int d=capbits-start;
        U m=mask(d),lowmask=mask(start),vmax=mask(ell);
        Words out;
        auto append=[&](U v,U wlow) {
            U w=wlow|((v&m)<<start);
            out.push_back(f.w.unshift(w,f.w.b)&~erased);
        };
        for(U t=0;t<=std::min(vmax,U(den-1));++t) {
            U base=(f.i2*(x+(t<<start)))&mask(capbits),wlow=base&lowmask;
            Wide z=base>>start;
            U last=(vmax-t)/den;
            Wide cell=Wide(1)<<L;
            if (abs(Wide(r))>cell) {
                for(U j=0;j<=last;++j) append(U(z+Wide(r)*j)&~mask(L),wlow);
            } else {
                Wide first=floordiv(z,cell),end=floordiv(z+Wide(r)*last,cell);
                if(first>end) std::swap(first,end);
                for(Wide j=first;j<=end;++j) append(U(j)<<L,wlow);
            }
        }
        unique(out);return out;
    }
    Words retained(U x) const {
        int b=f.w.b; U lm=mask(b), units=mask(b-L), rm=mask(start+b);
        U lost=band(start,L)|mask(std::max(0,start+L-b)),scale=mask(ell);
        U labels=mode=="independent"?1:std::min(U(den),scale+1);
        // The second residue uses all den classes even for a short raw digit.
        U labels2=mode=="independent"?1:U(den);
        Words out;
        for(U i=0;i<labels;++i) for(U j=0;j<labels2;++j) {
            U ref=f.i2*(x+(i<<start)+(j<<(start+b)));
            U low=ref&mask(start),w0=(ref>>start)&lm,w1=(ref>>(start+b))&lm;
            for(int di=-1;di<=1;++di) for(int dj=-1;dj<=1;++dj) {
                U a=(((w0>>L)+di)&units)<<L, z=(((w1>>L)+dj)&units)<<L;
                U w=low|(a<<start)|(z<<(start+b));
                U anchor=(f.w.unshift(w,b)&rm&~lost)|(w1<<(start+b));
                out.push_back(anchor);
            }
        }
        unique(out);return out;
    }
    // Forward-reachable exit carries of the first hole. Delayed terms have
    // no input there. A digit hull is queried with pinned crossing w bits.
    std::vector<SInt> exits(U constant,U guess,U cross,int width) const {
        std::vector<SInt> states{0};
        for(int i=0;i<width;i+=3) {
            int len=std::min(3,width-i),q=1<<len;
            std::vector<SInt> next;
            for(SInt carry:states){
                std::map<SInt,std::vector<int>> points;
                for(int x=0;x<q;++x){
                    Wide val=Wide(r)*x+SInt((constant>>i)&(q-1))+carry;
                    int w=(U(val)*inv(U(den)))&(q-1);
                    SInt out=SInt((val-Wide(den)*w)/q);
                    points[out].push_back(x|(w<<len));
                }
                for(auto& [out,pts]:points) {
                    int origin=pts.front(),piv[6]{};
                    for(int point:pts){
                        int z=point^origin;
                        while(z){int bit=std::bit_width(unsigned(z))-1;
                            if(!piv[bit]){piv[bit]=z;break;}z^=piv[bit];}
                    }
                    int fixed=(cross>>i)&(q-1),required=(guess>>i)&fixed;
                    // Project the affine hull onto its pinned coordinates.
                    int proj[3]{};
                    for(int axis:piv){int z=(axis>>len)&fixed;
                        while(z){int bit=std::bit_width(unsigned(z))-1;
                            if(!proj[bit]){proj[bit]=z;break;}z^=proj[bit];}}
                    int z=((origin>>len)&fixed)^required;
                    while(z&&proj[std::bit_width(unsigned(z))-1]) z^=proj[std::bit_width(unsigned(z))-1];
                    if(!z) next.push_back(out);
                }
            }
            std::sort(next.begin(),next.end());next.erase(std::unique(next.begin(),next.end()),next.end());
            states=std::move(next);
        }
        return states;
    }
    Words phase(U x) const {
        int p=capbits-start;
        U m=mask(p),lo=x&mask(start),wlow=f.i2*lo;
        U coef=0,cross=0,local=(holes>>start)&m;
        SInt cap=2+std::abs(r);
        for(auto [s,h]:taps){coef+=U(h)<<s;cap+=std::abs(h);if(s<p&&h)cross|=local&((m^local)>>s);}
        U constant=(coef*(wlow>>start))&m, reciprocal=inv(coef), raw=x>>start;
        Words labels;
        for(U guess:preGuesses){
            Words states{guess};
            for(auto run:exterior){
                int i=run.lo,w=run.size;U wm=mask(w);
                std::vector<SInt> cs;
                if(!i) cs={0};
                else if(hull && i<=std::countr_one(local) &&
                        std::all_of(taps.begin()+1,taps.end(),[&](auto t){return t.first>=i;}))
                    cs=exits(constant,guess,cross,i);
                else {
                    SInt stop=std::min<Wide>(cap,-Wide(cap)+wm);
                    for(SInt j=-cap;j<=stop;++j) cs.push_back(j);
                }
                Words next;
                for(U partial:states){
                    U prior=0;
                    for(auto [s,h]:taps) if(s<p) prior+=U(h)*(((partial&mask(i))<<s)>>i&wm);
                    U v=U(r)*((raw>>i)&wm)+((constant>>i)&wm)-prior;
                    for(auto carry:cs)next.push_back(partial|((((v+carry)*reciprocal)&wm)<<i));
                }
                unique(next);states=std::move(next);
            }
            for(U w:states) labels.push_back(f.w.unshift((wlow&mask(start))|((w&~local)<<start),f.w.b)&~erased);
        }
        unique(labels);return labels;
    }
    U trueAnchor(U x) const {
        U y=f.middle(x);
        if(mode=="phase" || mode=="scalar")return y&~erased;
        int b=f.w.b;
        U raw=x&~holes,u=(x>>start)&mask(ell),v=(x>>(start+b))&mask(ell),z=0,i=0,j=0;
        Wide t=0;
        if(mode!="independent"){
            i=u%den;z=u/den;t=floordiv(Wide(v)-Wide(c)*z,den);j=U(Wide(v)-Wide(c)*z-den*t);
        }
        U wbase=f.i2*(raw+(i<<start)+(j<<(start+b)));
        U w0=(wbase>>start)&mask(b),w1=(wbase>>(start+b))&mask(b);
        Wide lowChange=Wide(r)*(mode=="independent"?u:z);
        Wide carry=floordiv(w0+lowChange,Wide(1)<<b);
        Wide upperChange=mode=="independent"?Wide(c)*u+Wide(r)*v:Wide(r)*t;
        U actual=f.i2*x;
        if((((actual>>start)-w0-U(lowChange))&mask(b)) ||
           (((actual>>(start+b))-w1-U(upperChange+carry))&mask(b)))
            throw std::logic_error("upper limb identity");
        U lost=band(start,L)|mask(std::max(0,start+L-b));
        return (y&mask(start+b)&~lost)|(w1<<(start+b));
    }
    Words anchors(U x) const {
        x&=~holes;
        if(mode=="scalar")return scalar(x);
        U lowholes=holes&mask(capbits);
        if(mode=="phase" || U(den)>(1ull<<30) || U(den)*den*9>=(1ull<<std::popcount(lowholes))){
            // Exact raw completions win when the exterior-message upper bound is larger.
            bool exact=mode!="phase" || (preGuesses.size()*(2+std::abs(r)+std::abs(den))>=(1ull<<std::popcount(lowholes)));
            if(exact){
                Words a;
                for(U v=lowholes;;v=(v-1)&lowholes){a.push_back(trueAnchor(x|v));if(!v)break;}
                unique(a);return a;
            }
        }
        return mode=="phase"?phase(x):retained(x);
    }

};

int main(int argc,char** argv) try {
    if(argc!=10)throw std::runtime_error("n span mode K1 K2 G matrix plant|uniform|target plain|hull");
    auto num=[&](int i){return std::stoull(argv[i],nullptr,0);};
    int n=num(1),span=num(2);
    U rng=0xd887b29025c63c73ull+n;Mixer f{Model(n),num(4),num(5),num(6),inv(num(4)),inv(num(5))};
    Config cfg(f,argv[3],std::string(argv[9])=="hull");
    Observation obs(n,argv[7],0,0,rng);
    WordGrid grid{cfg.mode=="scalar"||cfg.mode=="phase"?n:cfg.capbits};
    int axes;std::cin>>axes;for(int i=0;i<axes;++i){U q,r;std::cin>>q>>r;grid.add(q,r);}
    U seed=randword(rng)&mask(n);std::string arg=argv[8];
    bool plant=arg=="plant",audit=plant||arg=="uniform";
    U target=plant?obs(f.f(seed),f.f(seed+f.g)):audit?(randword(rng)&mask(n)):num(8);
    Affine graph;
    for(int i=0;i<n;++i){graph.insert(obs.cols[0][i],{0,1ull<<i});graph.insert(obs.cols[1][i],{1ull<<i,0});}
    if(int(graph.null.size())!=n)throw std::runtime_error("row rank");
    auto packed=[&](Pair p){return Pair{cfg.pack(p.h),cfg.pack(p.l)};};
    Basis basis{};for(int i=0;i<n;++i)basis[i]=packed(graph.null[i]);
    int k=std::popcount(cfg.holes);Split chart(n,k,basis);
    if(span<chart.inner||span>n||span-chart.inner>=64||(!audit&&span<n))throw std::runtime_error("slice width");
    Pair root=packed(graph.solve(target));
    if(span<n&&plant)root=packed({f.f(seed+f.g),f.f(seed)})^at(chart.axes,randword(rng)&mask(span));
    if(audit){
        U auditCount=n<=13?(1ull<<n):96;
        U state=0x48c257ae350fc6bull;
        for(U i=0;i<auditCount;++i){
            U x=n<=13?i:randword(state)&mask(n);
            Words labels=cfg.mode=="scalar"?cfg.scalar(x&~cfg.holes):
                cfg.mode=="phase"?cfg.phase(x&~cfg.holes):cfg.retained(x&~cfg.holes);
            if(!std::binary_search(labels.begin(),labels.end(),cfg.trueAnchor(x)))
                throw std::logic_error("explicit projected/hull label missing");
        }
    }
    size_t side=1ull<<(k-chart.shared),common=1ull<<chart.shared;
    std::vector<Pair> left(side),right(side),shared(common);
    for(size_t i=0;i<side;++i){left[i]=at(chart.axes,i<<chart.shared);right[i]=at(chart.axes,i<<k);}
    for(size_t i=0;i<common;++i)shared[i]=at(chart.axes,i);
    U blocks=1ull<<(span-chart.inner),records=0,checks=0;Words answers;
    std::unordered_map<U,Words> cache; size_t cachedWords=0;
    auto phases=[&](U packed,bool high){
        U x=cfg.unpack(packed)&~cfg.holes;
        auto it=cache.find(x);
        if(it==cache.end()){
            Words v=cfg.anchors(x);for(auto& z:v)z=(z*f.i1)&mask(grid.n);
            if(cache.size()>=16384 || cachedWords+v.size()>(1u<<19)){cache.clear();cachedWords=0;}
            cachedWords+=v.size();it=cache.emplace(x,std::move(v)).first;
        }
        Words out=it->second;
        if(high)for(auto& z:out)z-=f.g;
        records+=out.size();return out;
    };
    for(U block=0;block<blocks;++block) {
        Pair base=root^at(chart.axes,block<<chart.inner);
        std::vector<Words> a(side);for(size_t i=0;i<side;++i)a[i]=phases(base.l^left[i].l,false);
        std::map<WordGrid::Key,std::vector<std::pair<size_t,U>>> table;
        size_t nleft=0;
        for(auto& l:a)nleft+=l.size();
        bool scan=nleft<=48;
        if(!scan&&!grid.axes.empty())for(size_t i=0;i<side;++i)for(U l:a[i])table[grid.key(l)].emplace_back(i,l);
        for(size_t j=0;j<side;++j){
            Words h=phases(base.h^right[j].h,true);std::vector<size_t> hits;
            if(grid.axes.empty()) {
                for(size_t i=0;i<side;++i)hits.push_back(i);
            } else if(scan) {
                for(size_t i=0;i<side;++i){
                    bool good=false;
                    for(U r:h){for(U l:a[i])if(grid.passes(r-l)){good=true;break;}if(good)break;}
                    if(good)hits.push_back(i);
                }
            } else {
                std::vector<bool> seen(side);
                for(U r:h){
                    if(hits.size()==side)break;
                    grid.neighbors(grid.key(r),[&](const auto& key){
                        auto it=table.find(key);
                        if(it!=table.end())for(auto [i,l]:it->second)
                            if(!seen[i]&&grid.passes(r-l)){seen[i]=true;hits.push_back(i);}
                    });
                }
            }
            for(size_t i:hits)for(auto v:shared){
                Pair q=base^left[i]^right[j]^v;
                U l=cfg.unpack(q.l),hword=cfg.unpack(q.h),u=f.undo(l);++checks;
                if(f.f(u+f.g)==hword){if(audit)answers.push_back(u);else std::cout<<u<<'\n';}
            }
        }
    }
    if(!audit)return 0;
    if(span==64)throw std::runtime_error("reference domain");
    U total=1ull<<span;Words expected;
    for(U i=0;i<total;++i){
        if(span==n){if(obs(f.f(i),f.f(i+f.g))==target)expected.push_back(i);}
        else {Pair q=root^at(chart.axes,i);U u=(f.undo(cfg.unpack(q.h))-f.g)&mask(n);
            if(f.f(u)==cfg.unpack(q.l))expected.push_back(u);}
    }
    std::sort(expected.begin(),expected.end());std::sort(answers.begin(),answers.end());
    if(expected!=answers)throw std::logic_error("independent full seed list mismatch");
    std::cout<<n<<','<<span<<','<<k<<','<<chart.shared<<','<<total<<','<<records<<','<<checks<<','<<answers.size()<<'\n';
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
