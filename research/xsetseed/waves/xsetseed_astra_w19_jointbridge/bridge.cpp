// Whole-output quotient join. Reuse the campaign's mixer, matrix and inverse.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#define main wave12_main
#include "../xsetseed_astra_w12_affinesplit/audit.cpp"
#undef main
#pragma GCC diagnostic pop

static U band(int s,int w) { return w ? mask(w)<<s : 0; }
static U copies(U v,int b) {
    U out=0;
    while(v) {out|=v;v>>=b;}
    return out;
}
static Wide floor_div(Wide x,Wide y) {return x/y-(x%y<0);}
struct Hole { int s,w,L; };
struct Tag {
    U residue,anchor,lo=0,hi=0;
    auto operator<=>(const Tag&) const = default;
    bool sameLabel(const Tag& t) const {return residue==t.residue&&anchor==t.anchor;}
};
struct Side {
    const Mixer& f;
    int cap,top,s=0,L=0,upper=0;
    long long d,A,C;
    std::vector<Hole> holes;
    U raw=0,clear=0,lower=0,pre=0,Q,Qv;
    bool scalar,equal;
    Side(const Mixer& f,int cap,bool scalar,long long d,long long A,long long C,U Q,U Qv,bool equal)
        :f(f),cap(cap),d(d),A(A),C(C),Q(Q),Qv(Qv),scalar(scalar),equal(equal) {
        int count;
        std::cin>>top>>count;
        raw=band(f.w.n-top,top);
        for(int k=0;k<count;++k) {
            Hole v; std::cin>>v.s>>v.w>>v.L;
            holes.push_back(v);raw|=band(v.s,v.w);pre|=band(v.s,v.L);
        }
        s=holes.front().s;
        if(scalar) {
            lower=mask(s);
            clear=copies(pre|band(cap,f.w.n-cap),f.w.b)&lower;
        } else {
            L=holes.front().L;upper=s+f.w.b;
            lower=mask(upper);
            clear=(copies(pre|band(cap,f.w.n-cap),f.w.b)&lower);
        }
    }
    U label(U x) const {
        if(scalar) {
            U code=0;
            for(auto h:holes) code=code*std::min(U(d),1ull<<h.w)+((x>>h.s)&mask(h.w))%U(d);
            return code;
        }
        U u=(x>>s)&mask(holes[0].w);
        U v=(x>>upper)&mask(holes[1].w);
        return (u+(equal?v:0))%Q+Q*(v%Qv);
    }
    int firstBits() const {
        if(scalar)return 0;
        return std::min(std::countr_zero(Q),equal?1:holes[0].w);
    }
    int linearBits() const {
        return firstBits()+(scalar?0:std::min(std::countr_zero(Qv),holes[1].w));
    }
    U linearLabel(U code) const {
        if(scalar)return 0;
        int lo=firstBits(),hi=linearBits()-lo;
        return ((code%Q)&mask(lo))|(((code/Q)&mask(hi))<<lo);
    }
    U anchor(U y,U base,U label) const {
        int high=scalar?s:upper;
        U a=(y&lower&~clear)|(base&mask(cap)&~mask(high));
        if(!scalar)a+=(((label%Q)*U(C)+(label/Q)*U(A))<<upper);
        return a&mask(cap);
    }
    Tag actual(U x) const {
        U ext=x&~raw,code=label(x);
        if(scalar) for(auto h:holes) ext+=((((x>>h.s)&mask(h.w))%U(d))<<h.s);
        return {code,anchor(f.middle(x),ext*f.i2,code)};
    }
    std::vector<Tag> tags(U ext) const {
        std::vector<Tag> out;
        auto emit=[&](U preword,U base,U code,U lo=0,U hi=0) {
            out.push_back({code,anchor(f.w.unshift(preword&mask(cap),f.w.b),base,code),lo,hi});
        };
        if(scalar) {
            auto residues=[&](auto&& self,size_t i,U x,U code)->void {
                if(i<holes.size()) {
                    auto h=holes[i];
                    U radix=std::min(U(d),1ull<<h.w);
                    for(U j=0;j<radix;++j)
                        self(self,i+1,x+(j<<h.s),code*radix+j);
                    return;
                }
                U base=x*f.i2;
                auto carries=[&](auto&& next,size_t k,U w,U lo,U hi)->void {
                    if(k==holes.size()) {emit(w&~pre,base,code,lo,hi);return;}
                    auto h=holes[k];
                    U digit=(x>>h.s)&mask(h.w),last=(mask(h.w)-digit)/U(d);
                    if(h.s+h.L==cap) {
                        next(next,k+1,w,lo,hi|(last<<h.s));
                        return;
                    }
                    U unit=1ull<<(h.s+h.L);
                    Wide start=(w>>h.s)&mask(h.L),cell=Wide(1)<<h.L;
                    Wide exit=floor_div(start+Wide(A)*last,cell);
                    for(Wide c=std::min(Wide(0),exit);c<=std::max(Wide(0),exit);++c) {
                        Wide left=c*cell-start,right=(c+1)*cell-1-start;
                        if(A<0) {std::swap(left,right);left=-left;right=-right;}
                        Wide step=A<0?-Wide(A):Wide(A);
                        U lower=U(std::max(Wide(0),-floor_div(-left,step)));
                        U upper=U(std::min(Wide(last),floor_div(right,step)));
                        next(next,k+1,w+U(c)*unit,lo|(lower<<h.s),hi|(upper<<h.s));
                    }
                };
                carries(carries,0,base,0,0);
            };
            residues(residues,0,ext,0);
        } else {
            U base=(ext*f.i2)&mask(cap);
            U low=base&mask(s);
            U p0=(base>>s)&mask(f.w.b),p1=base>>upper;
            U umax=mask(holes[0].w),vmax=mask(holes[1].w);
            Wide lowEnd=Wide(A)*umax,cell=Wide(1)<<L;
            Wide first0=floor_div((p0&mask(L))+std::min(Wide(0),lowEnd),cell);
            Wide last0=floor_div((p0&mask(L))+std::max(Wide(0),lowEnd),cell);
            Wide uEnd=Wide(C)*umax+floor_div(p0+lowEnd,Wide(1)<<f.w.b);
            Wide vEnd=Wide(A)*vmax;
            Wide first1=floor_div((p1&mask(L))+std::min(Wide(0),uEnd)+std::min(Wide(0),vEnd),cell);
            Wide last1=floor_div((p1&mask(L))+std::max(Wide(0),uEnd)+std::max(Wide(0),vEnd),cell);
            if(L==f.w.b)first0=last0=0;
            if(L>=cap-upper)first1=last1=0;
            for(Wide i=first0;i<=last0;++i) for(Wide j=first1;j<=last1;++j) {
                U lo=(p0>>L)+U(i),hi=(p1>>L)+U(j);
                U w=low|(((lo<<L)&mask(f.w.b))<<s)|(((hi<<L)&mask(cap-upper))<<upper);
                for(U u=0;u<std::min(Q,1+umax+(equal?vmax:0));++u)
                    for(U v=0;v<std::min(Qv,1+vmax);++v)emit(w,base,u+Q*v);
            }
        }
        std::sort(out.begin(),out.end());
        out.erase(std::unique(out.begin(),out.end()),out.end());
        return out;
    }
};
struct Axis {U q,r,cycle;int shift;};
struct PhaseGrid {
    U m;
    std::vector<Axis> axes;
    explicit PhaseGrid(int cap):m(mask(cap)) {
        int d;std::cin>>d;
        for(int i=0;i<d;++i) {
            U q,r;std::cin>>q>>r;
            if(r>=(1ull<<(cap-1)))continue;
            int shift=std::bit_width(r?r-1:0);
            axes.push_back({q,r,mask(cap-shift),shift});
        }
    }
    std::vector<U> key(U v) const {
        std::vector<U> k;
        for(auto a:axes) k.push_back(((v*a.q)&m)>>a.shift);
        return k;
    }
    bool accepts(U v) const {
        for(auto a:axes) {
            U z=(v*a.q)&m;
            if(std::min(z,(-z)&m)>a.r) return false;
        }
        return true;
    }
    template<class F> void visit(std::vector<U>& k,size_t i,F& use) const {
        if(i==axes.size()) {use(k);return;}
        U x=k[i],cycle=axes[i].cycle;
        visit(k,i+1,use);
        k[i]=(x+1)&cycle;visit(k,i+1,use);
        if(cycle>1) {k[i]=(x-1)&cycle;visit(k,i+1,use);}
        k[i]=x;
    }
};
// Both the cyclic residues and the complete binary syndrome are lookup keys.
struct LiftKey {
    U syndrome,l,r;
    auto operator<=>(const LiftKey&) const = default;
};
struct Coordinate {bool right;Hole h;U d,base;int offset;};
struct LiftBucket {
    std::vector<Pair> points;
    std::map<PackedType,std::vector<Pair>> boxes;
    template<class F> void report(const std::vector<Coordinate>& coords,Tag left,Tag right,F use) {
        if(coords.empty()) {for(Pair v:points)use(v);return;}
        auto endpoints=[&](const Coordinate& c) {
            Tag t=c.right?right:left;
            return std::pair{(t.lo>>c.h.s)&mask(c.h.w),(t.hi>>c.h.s)&mask(c.h.w)};
        };
        auto digit=[](Pair p,const Coordinate& c) {return (((c.right?p.h:p.l)>>c.h.s)&mask(c.h.w))/c.d;};
        if(points.size()<=64) {
            for(Pair p:points) {
                bool good=true;
                for(auto c:coords) {
                    auto [lo,hi]=endpoints(c);U z=digit(p,c);
                    if(z<lo||z>hi) {good=false;break;}
                }
                if(good)use(p);
            }
            return;
        }
        if(boxes.empty()) for(Pair p:points) {
            auto index=[&](auto&& next,size_t i,PackedType key)->void {
                if(i==coords.size()){boxes[key].push_back(p);return;}
                auto c=coords[i];
                for(U node=c.base+digit(p,c);node;node>>=1)
                    next(next,i+1,key|(PackedType(node)<<c.offset));
            };
            index(index,0,0);
        }
        auto query=[&](auto&& next,size_t i,PackedType key)->void {
            if(i==coords.size()) {
                auto it=boxes.find(key);
                if(it!=boxes.end())for(Pair p:it->second)use(p);
                return;
            }
            auto c=coords[i];auto [lo,hi]=endpoints(c);
            for(U a=c.base+lo,b=c.base+hi+1;a<b;a>>=1,b>>=1) {
                if(a&1)next(next,i+1,key|(PackedType(a++)<<c.offset));
                if(b&1)next(next,i+1,key|(PackedType(--b)<<c.offset));
            }
        };
        query(query,0,0);
    }
};
template<class F> static void subsets(U bits,F use) {
    U x=0;
    do {use(x);x=(x-bits)&bits;}while(x);
}
struct Record { U ext,syndrome,phase;Tag tag; };
struct Projection {
    int width,rank=0;
    std::array<PackedType,128> basis{};
    std::array<std::array<PackedType,256>,16> lut{};
    explicit Projection(int width):width(width) {
        if(width>128)throw std::runtime_error("augmented syndrome exceeds 128 bits");
    }
    PackedType reduce(PackedType x) const {
        for(int i=width-1;i>=0;--i)if((x>>i)&1)x^=basis[i];
        return x;
    }
    void insert(PackedType x) {
        x=reduce(x);
        if(!x)return;
        for(int i=width-1;i>=0;--i)if((x>>i)&1){basis[i]=x;++rank;return;}
    }
    void prepare() {
        for(int i=0;8*i<width;++i)for(int x=1;x<256;++x)
            lut[i][x]=reduce(PackedType(x)<<(8*i));
    }
    PackedType key(PackedType x) const {
        PackedType y=0;
        for(int i=0;i*8<width;++i){y^=lut[i][int(x&255)];x>>=8;}
        return y;
    }
};
int main() try {
    int n,cap,kind,sharedQ;
    U K1,K2,G,Q,Qv,salt,activeL,activeR;
    long long d,A,C;
    std::string matrix,targetMode;
    if(!(std::cin>>n>>cap>>kind>>K1>>K2>>G>>d>>A>>C>>Q>>Qv>>sharedQ))
        throw std::runtime_error("missing chart");
    Mixer f{Model(n),K1,K2,G,inv(K1),inv(K2)};
    Side l(f,cap,kind==0,d,A,C,Q,Qv,sharedQ),r(f,cap,kind==0,d,A,C,Q,Qv,sharedQ);
    PhaseGrid grid(cap);
    std::cin>>matrix>>targetMode>>salt>>activeL>>activeR;
    Observation obs(n,matrix,0,0,salt);
    Affine full,hole;
    auto addcols=[&](Affine& b,int side,U pos) {
        while(pos) {
            int i=std::countr_zero(pos);
            b.insert(obs.cols[side][i],{0,0});pos&=pos-1;
        }
    };
    addcols(full,0,f.w.m);addcols(full,1,f.w.m);
    if(full.null.size()!=size_t(n))throw std::runtime_error("row rank");
    if((l.raw&~activeL)||(r.raw&~activeR))throw std::runtime_error("section omits raw holes");
    addcols(hole,0,l.raw);addcols(hole,1,r.raw);
    int linear=l.linearBits()+r.linearBits(),rightOffset=n+l.linearBits();
    Projection projection(n+linear);
    auto extend=[&](const Side& side,int branch,int offset) {
        for(U bits=side.raw;bits;bits&=bits-1) {
            int i=std::countr_zero(bits);
            U tag=side.linearLabel(side.label(1ull<<i));
            projection.insert(obs.cols[branch][i]|(PackedType(tag)<<offset));
        }
    };
    extend(l,0,n);extend(r,1,rightOffset);projection.prepare();
    int mixedNullity=std::popcount(l.raw)+std::popcount(r.raw)-projection.rank;
    U seed=randword(salt)&f.w.m,pl=f.f(seed),pr=f.f(seed+G);
    bool audit=targetMode=="plant"||targetMode=="uniform";
    U target=targetMode=="plant"?obs(pl,pr):targetMode=="uniform"?
        randword(salt)&f.w.m:std::stoull(targetMode,nullptr,0);
    if(target&~f.w.m)throw std::runtime_error("target outside word width");
    U fixL=pl&~activeL,fixR=pr&~activeR;
    if(!audit&&(activeL!=f.w.m||activeR!=f.w.m))throw std::runtime_error("fixed output needs full domain");
    std::vector<Coordinate> coordinates;
    int keyBits=0;
    for(auto side:{&l,&r}) if(side->scalar)for(auto h:side->holes) {
        U last=mask(h.w)/U(side->d);
        if(!last)continue;
        int width=std::bit_width(last);
        coordinates.push_back({side==&r,h,U(side->d),1ull<<width,keyBits});
        keyBits+=width+1;
    }
    if(keyBits>128)throw std::runtime_error("range keys exceed native capacity");
    std::map<LiftKey,LiftBucket> lifts;
    subsets(l.raw,[&](U a){subsets(r.raw,[&](U b){
        lifts[{obs(a,b),l.label(a),r.label(b)}].points.push_back({b,a});
    });});
    if(audit) for(auto side:{&l,&r}) {
        U count=n<=13?1ull<<n:128;
        for(U i=0;i<count;++i) {
            U x=n<=13?i:randword(salt)&f.w.m;
            auto ts=side->tags(x&~side->raw);
            Tag actual=side->actual(x);
            auto compatible=[&](Tag t) {
                if(!t.sameLabel(actual))return false;
                if(side->scalar)for(auto h:side->holes) {
                    U z=((x>>h.s)&mask(h.w))/U(side->d);
                    if(z<((t.lo>>h.s)&mask(h.w))||z>((t.hi>>h.s)&mask(h.w)))return false;
                }
                return true;
            };
            if(std::count_if(ts.begin(),ts.end(),compatible)!=1)
                throw std::logic_error("actual anchored residue absent");
        }
    }
    using Cell=std::pair<PackedType,std::vector<U>>;
    std::map<Cell,std::vector<Record>> table;
    U records=0,probes=0,hits=0;
    subsets(activeL&~l.raw,[&](U x){
        U ext=fixL|x,syn=obs(ext,0);
        for(Tag t:l.tags(ext)) {
            U pos=t.anchor*f.i1;
            auto q=projection.key(syn|(PackedType(l.linearLabel(t.residue))<<n));
            table[{q,grid.key(pos)}].push_back({ext,syn,pos,t});++records;
        }
    });
    Words answers;
    subsets(activeR&~r.raw,[&](U x){
        U ext=fixR|x,syn=target^obs(0,ext);
        for(Tag t:r.tags(ext)) {
            ++records;
            U pos=t.anchor*f.i1-G;
            auto q=projection.key(syn|(PackedType(r.linearLabel(t.residue))<<rightOffset));
            auto k=grid.key(pos);
            auto use=[&](const std::vector<U>& key){
                auto found=table.find({q,key});
                if(found==table.end())return;
                for(const auto& a:found->second) {
                    if(!grid.accepts(pos-a.phase))continue;
                    ++probes;
                    auto v=lifts.find({syn^a.syndrome,a.tag.residue,t.residue});
                    if(v==lifts.end())continue;
                    v->second.report(coordinates,a.tag,t,[&](Pair lift) {
                        ++hits;
                        U left=a.ext|lift.l,right=ext|lift.h,u=f.undo(left);
                        if(f.f(u+G)==right && l.actual(left).sameLabel(a.tag) && r.actual(right).sameLabel(t))
                            answers.push_back(u);
                    });
                }
            };
            grid.visit(k,0,use);
        }
    });
    std::sort(answers.begin(),answers.end());
    if(!audit) {for(U u:answers)std::cout<<u<<'\n';return 0;}
    Words expected;
    if(activeL==f.w.m && activeR==f.w.m && n<64) {
        for(U u=0;u<=f.w.m;++u)if(obs(f.f(u),f.f(u+G))==target)expected.push_back(u);
    } else {
        subsets(activeL,[&](U x){
            U left=fixL|x,u=f.undo(left),right=f.f(u+G);
            if(f.f(u)!=left)throw std::logic_error("native oracle inverse");
            if((right&~activeR)==fixR&&obs(left,right)==target)expected.push_back(u);
        });
        std::sort(expected.begin(),expected.end());
    }
    if(expected!=answers)throw std::logic_error("sorted seed lists differ");
    if(!l.scalar&&!sharedQ&&std::has_single_bit(Q)&&std::has_single_bit(Qv)
       &&Wide(hits)!=Wide(probes)*(Wide(1)<<mixedNullity))throw std::logic_error("linear residue quotient count");
    std::cout<<n<<','<<std::popcount(activeL)<<','<<hole.null.size()<<','<<linear<<','<<mixedNullity<<','<<records<<','<<probes<<','
             <<hits<<','<<answers.size()<<'\n';
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
