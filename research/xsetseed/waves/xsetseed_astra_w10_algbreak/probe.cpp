// Uses the earlier wave's binary basis, graph split and word helpers.
#include "../xsetseed_astra_w2_invgraph/common.hpp"
#include <cassert>
#include <iostream>
#include <map>
#include <string>

using Words = std::vector<U>;
using Axes = std::vector<std::pair<U, U>>;

struct Mixer {
    int n, a, b;
    U m, k1, k2, g;
    U undo(U z, int shift) const {
        for (int s = shift; s < n; s *= 2) z ^= z >> s;
        return z;
    }
    U raw(U u) const { return (u & m) ^ ((u & m) >> a); }
    U from_raw(U v) const {
        U y = (v * k1) & m;
        return ((y ^ (y >> b)) * k2) & m;
    }
    U H(U u) const { return from_raw(raw(u)); }
    U Y(U x) const { return undo((x * inv(k2)) & m, b); }
    U seed(U x) const { return undo((Y(x) * inv(k1)) & m, a); }
};

struct LinearMap {
    std::array<U,64> cols{};
    std::array<std::array<U,256>,8> table{};
    int bytes;
    LinearMap(const std::array<U,64>& c, int n): cols(c), bytes((n+7)/8) {
        for (int j = 0; j < bytes; ++j)
            for (unsigned i = 1; i < 256; ++i)
                table[j][i] = table[j][i & (i-1)] ^ c[8*j+std::countr_zero(i)];
    }
    U operator()(U x) const {
        U y = 0;
        for (int j = 0; j < bytes; ++j, x >>= 8) y ^= table[j][x & 255];
        return y;
    }
};

struct Observations {
    LinearMap l, r;
    U operator()(Pair x) const { return l(x.l) ^ r(x.h); }
};

Observations make_matrix(int n, int family, U seed, int lowleft=0) {
    auto l = random_matrix(n,seed).col, r = random_matrix(n,seed).col;
    if (family == 1) {
        auto mix = random_matrix(n,seed).col;
        for (int j = 0; j < n; ++j) {
            l[j] = lin(mix, l[j] & ~1ULL);
            r[j] = lin(mix, r[j] & ~2ULL);
        }
    } else if (family == 2 || family == 5) {
        r = l;
    } else if (family == 3) {
        r = {};
    } else if (family == 6) {
        auto mix = random_matrix(n,seed).col;
        for (int j=0; j<n; ++j) {
            l[j] = j<lowleft ? mix[j] : 0;
            r[j] = j<n-lowleft ? mix[j+lowleft] : 0;
        }
    }
    return {LinearMap(l,n), LinearMap(r,n)};
}

struct Fiber {
    std::array<U,64> piv{};
    Basis images{}, kernel{};
    int nullity = 0;
    Fiber(const Observations& M, int n, int p = 0, int q = 0) {
        for (int side = 0; side < 2; ++side)
            for (int j = side ? q : p; j < n; ++j) {
                U bit = 1ULL << j, v = side ? M.r.cols[j] : M.l.cols[j];
                Pair x = side ? Pair{bit,0} : Pair{0,bit};
                while (v) {
                    int i = std::bit_width(v)-1;
                    if (!piv[i]) { piv[i] = v; images[i] = x; break; }
                    v ^= piv[i];
                    x = x ^ images[i];
                }
                if (!v) kernel[nullity++] = x;
            }
    }
    bool solve(U t, Pair& answer) const {
        while (t) {
            int i = std::bit_width(t)-1;
            if (!piv[i]) return false;
            t ^= piv[i];
            answer = answer ^ images[i];
        }
        return true;
    }
};

std::vector<Pair> sums(const Basis& axes, int start, int len) {
    std::vector<Pair> out(1ULL << len);
    for (U i = 1; i < out.size(); ++i)
        out[i] = out[i & (i-1)] ^ axes[start+std::countr_zero(i)];
    return out;
}

using Key = std::array<unsigned,4>;

struct Grid {
    Axes axes;
    int bits;
    std::array<unsigned,4> shift{}, bins{};
    Grid(Axes a, int b): axes(a), bits(b) {
        assert(axes.size() <= shift.size());
        for (unsigned i = 0; i < axes.size(); ++i) {
            U rad = std::max(1ULL, axes[i].second);
            shift[i] = std::min<unsigned>(bits, std::bit_width(rad-1));
            bins[i] = 1U << (bits-shift[i]);
        }
    }
    Key key(U v) const {
        Key key{};
        for (unsigned i = 0; i < axes.size(); ++i)
            key[i] = ((v*axes[i].first) & mask(bits)) >> shift[i];
        return key;
    }
    template<class Visit>
    void neighbors(Key& key, unsigned i, Visit& visit) const {
        if (i >= key.size() || i >= axes.size()) {visit(key); return;}
        unsigned cur = key[i], count = std::min(3U,bins[i]);
        for (unsigned k = 0; k < count; ++k) {
            key[i] = (cur + bins[i] - 1 + k) % bins[i];
            neighbors(key,i+1,visit);
        }
        key[i] = cur;
    }
};

struct Counts { U outer=0, leaves=0, keys=0; };

Words high_stride(const Mixer& f, const Observations& M, U t, int k,
                  int origin, const Axes& axes, Counts& count) {
    const Fiber graph(M,f.n);
    assert(graph.nullity == f.n);
    Pair base{};
    if (!graph.solve(t,base)) return {};
    Split split(f.n,k,graph.kernel);
    int c = split.shared;
    auto common = sums(split.axes,0,c);
    auto left = sums(split.axes,c,k-c);
    auto right = sums(split.axes,k,k-c);
    const Grid grid(axes,f.n-k);
    const U low = mask(f.n-k);
    auto anchor = [&](U x){ return f.undo((x*inv(f.k2)) & low,f.b) & low; };
    Words ans;
    std::vector<std::pair<Key,int>> table(left.size());
    for (U i = 0; i < (1ULL << (f.n-split.inner)); ++i) {
        Pair x = base ^ at(split.axes,i << split.inner);
        for (unsigned j = 0; j < left.size(); ++j)
            table[j] = {grid.key(anchor(x.l ^ left[j].l) + origin),int(j)};
        std::sort(table.begin(),table.end());
        count.outer += left.size() + right.size();
        for (Pair v : right) {
            Key search = grid.key(anchor(x.h ^ v.h));
            auto inspect = [&](const Key& cell){
                ++count.keys;
                auto lo = std::lower_bound(table.begin(),table.end(),std::make_pair(cell,-1));
                for (; lo != table.end() && lo->first == cell; ++lo) {
                    Pair point = x ^ left[lo->second] ^ v;
                    for (Pair z : common) {
                        ++count.leaves;
                        Pair y = point ^ z;
                        U u = f.seed(y.l);
                        if (f.H(u+f.g) == y.h) ans.push_back(u);
                    }
                }
            };
            grid.neighbors(search,0,inspect);
        }
    }
    return ans;
}

struct Run { int lo, hi; bool bad; };

Words forward(const Mixer& f, const Observations& M, U target, int P, int Q,
              Counts& count, bool shadows) {
    int p = shadows || P == f.n ? P : P-f.b, q = shadows || Q == f.n ? Q : Q-f.b;
    assert(p >= 0 && q >= 0 && P >= Q);
    Fiber lift(M,f.n,p,q);
    std::vector<Run> runs;
    U badbits = 0;
    for (int i=0; i<Q; ++i) {
        bool bad = i + ((f.n-1-i)/f.a)*f.a >= P;
        if (bad) badbits |= 1ULL << i;
        if (runs.empty() || runs.back().bad != bad || i == f.n-f.a)
            runs.push_back({i,i+1,bad});
        else runs.back().hi = i+1;
    }
    Words ans;
    auto lift_pair = [&](U vl, U vr, Pair prefix) {
        ++count.outer;
        Pair completion = prefix;
        if (!lift.solve(target ^ M(prefix), completion)) return;
        Pair y = completion;
        for (U i=0; i<(1ULL<<lift.nullity); ++i) {
            if (i) y=y ^ lift.kernel[std::countr_zero(i)];
            ++count.leaves;
            U u = f.seed(y.l);
            if ((f.raw(u) & mask(P)) == vl && (f.raw(u+f.g) & mask(Q)) == vr
                && f.H(u+f.g) == y.h) ans.push_back(u);
        }
    };
    auto emit = [&](U vl, U vr) {
        if (!shadows) {
            lift_pair(vl,vr,{f.from_raw(vr)&mask(q), f.from_raw(vl)&mask(p)});
            return;
        }
        for (U l=0; l<(1ULL<<std::min(p,f.n-f.b)); ++l)
            for (U r=0; r<(1ULL<<std::min(q,f.n-f.b)); ++r)
                lift_pair(vl,vr,{(((vr*f.k1)^r)*f.k2)&mask(q),
                                 (((vl*f.k1)^l)*f.k2)&mask(p)});
    };
    auto good = [&](auto&& self, unsigned idx, U vl, U vr, U u) -> void {
        while (idx < runs.size() && runs[idx].bad) ++idx;
        if (idx == runs.size()) { emit(vl,vr); return; }
        auto [lo,hi,bad] = runs[idx];
        int len = hi-lo;
        bool second = lo+f.a < f.n;
        U chunk = mask(len), vals[4];
        int num = 0;
        for (int c=0; c<=int(lo!=0); ++c)
            for (int e=0; e<=int(second); ++e) {
                U x = (u >> lo) + (f.g >> lo) + c;
                U y = second ? (u >> (lo+f.a)) + (f.g >> (lo+f.a)) + e : 0;
                U symbol = ((x^y) & chunk) << lo;
                if (std::find(vals,vals+num,symbol) == vals+num) vals[num++] = symbol;
            }
        for (int j=0; j<num; ++j) self(self,idx+1,vl,vr | vals[j],u);
    };
    auto bad = [&](auto&& self, int i, unsigned states, U vl, U vr) -> void {
        if (i == Q) {
            U free = mask(P) & ~badbits;
            for (U z=free;; z=(z-1)&free) {
                U v = vl | z;
                good(good,0,v,vr,f.undo(v,f.a));
                if (!z) break;
            }
            return;
        }
        if (!(badbits >> i & 1)) { self(self,i+1,15,vl,vr); return; }
        unsigned next[4]{};
        int g = (f.g>>i)&1, h = (f.g>>(i+f.a))&1;
        for (unsigned state=0; state<4; ++state) if (states >> state & 1)
            for (int l=0; l<2; ++l) for (int z=0; z<2; ++z) {
                int L = l+g+(state&1), H = z+h+(state>>1);
                next[(l^z) | (((L^H)&1)<<1)] |= 1U<<((L>>1)|((H>>1)<<1));
            }
        for (unsigned x=0; x<4; ++x) if (next[x])
            self(self,i+1,next[x],vl | (U(x&1)<<i),vr | (U(x>>1)<<i));
    };
    bad(bad,0,15,0,0);
    return ans;
}

struct Basis64 {
    std::array<U,64> rows{};
    int dim=0;
    U reduce(U x) const {
        for (int i = int(std::bit_width(x))-1; i>=0; --i)
            if ((x >> i)&1) x ^= rows[i];
        return x;
    }
    void add(U x) {
        while (x) {
            int i=std::bit_width(x)-1;
            if (!rows[i]) { rows[i]=x; ++dim; return; }
            x ^= rows[i];
        }
    }
};

// Any cut of the variables separates the center of a star from a leaf.
int star_rank(Words coefficients, unsigned h, int n) {
    for (unsigned j=0; j<h; ++j) {
        U step=1ULL<<j;
        for (U start=0; start<coefficients.size(); start+=2*step)
            for (U i=start; i<start+step; ++i) coefficients[i+step]^=coefficients[i];
    }
    int weakest=n;
    for (unsigned j=1; j<h; ++j) {
        U edge=1ULL|(1ULL<<j), free=(coefficients.size()-1)^edge;
        Basis64 span;
        for (U z=0;;z=(z-free)&free) {
            span.add(coefficients[z|edge]);
            if (span.dim==n || z==free) break;
        }
        weakest=std::min(weakest,span.dim);
    }
    return weakest;
}

// Computes the maximal quotient for the chosen fixed positional split,
// then actually joins the quotient keys and compares every returned answer.
int cube_quotient(const Mixer& f,const Observations& M,U base,const Words& free,
                  bool raw, U& accepted, U& solutions, int& star) {
    unsigned h = free.size();
    U A = 1ULL<<(h/2), B=1ULL<<(h-h/2);
    auto seed = [&](U x){return raw ? f.undo(x,f.a) : x;};
    Words syn(A*B), word(A*B), truth, got;
    for (U i=0; i<A*B; ++i) {
        if (i) word[i]=word[i&(i-1)] ^ free[std::countr_zero(i)];
        U u=seed(base^word[i]);
        syn[i]=M({f.H(u+f.g),f.H(u)});
    }
    if (f.n==64) star=star_rank(syn,h,f.n);
    Basis64 V;
    for (U j=1; j<B && V.dim<f.n; ++j) for (U i=1; i<A && V.dim<f.n; ++i)
        V.add(syn[i+A*j]^syn[i]^syn[A*j]^syn[0]);
    U target=syn[(A*B)/3];
    std::vector<std::pair<U,U>> left;
    for (U i=0;i<A;++i) left.emplace_back(V.reduce(syn[i]),i);
    std::sort(left.begin(),left.end());
    for (U j=0;j<B;++j) {
        U key=V.reduce(target^syn[0]^syn[A*j]);
        auto it=std::lower_bound(left.begin(),left.end(),std::make_pair(key,0ULL));
        for (;it!=left.end() && it->first==key;++it) {
            ++accepted;
            U i=A*j+it->second;
            if (syn[i]==target) got.push_back(seed(base^word[i]));
        }
    }
    for (U i=0;i<A*B;++i) if (syn[i]==target) truth.push_back(seed(base^word[i]));
    std::sort(truth.begin(),truth.end());
    std::sort(got.begin(),got.end());
    assert(got==truth);
    solutions += got.size();
    return f.n-V.dim;
}

// The largest dyadic cell of the threshold partition for this long label.
std::pair<U,Words> physical_cube(const Mixer& f,int P,U l,U upper) {
    int h=2*f.a-P, pos=P-f.a;
    assert(h>0 && h<=f.a && pos>=0 && P>=f.a);
    U base=l | (upper<<(P+h)), u=f.undo(base,f.a);
    U block=mask(h);
    U carry=((u & mask(pos))+(f.g & mask(pos))) >> pos;
    U threshold=(1ULL<<h)-(((f.g >> pos)&block)+carry);
    int depth=h;
    U start=0;
    // In the masked digit the threshold separates [0,T) and [T,2^h).
    // Choose the larger child's aligned half (or the entire interval).
    if (threshold && threshold!=(1ULL<<h)) {
        --depth;
        if (threshold < (1ULL<<depth)) start = 1ULL<<depth;
    }
    U maskband=(u>>pos)&block;
    base |= ((start ^ maskband) & ~mask(depth))<<P;
    Words free;
    for (int i=0;i<depth;++i) free.push_back(1ULL<<(P+i));
    return {base,free};
}

void cubes(int n) {
    U state=0xa24baed4963ee407ULL^n;
    int a=(30*n+32)/64,b=(27*n+32)/64;
    Mixer f{n,a,b,mask(n),K1,K2,G & mask(n)};
    auto M=make_matrix(n,0,944+n);
    for (int family=0;family<3;++family) {
        int P=(family==1 ? (40*n+32)/64 : n-(n-a)/2);
        int trials=n==64 ? 8 : 24, minr=n,maxr=0,minh=n,maxh=0;
        U candidates=0,solutions=0;
        int full_stars=0, weakest_star=n;
        for (int trial=0; trial<trials; ++trial) {
            U sample=randword(state)&f.m, base;
            Words free;
            if (family<2) {
                U l=f.raw(sample)&mask(P), hi=f.raw(sample)>>(2*a);
                std::tie(base,free)=physical_cube(f,P,l,hi);
                U right=f.raw(f.undo(base,a)+f.g) & mask(P-a);
                for (U j=0;j<(1ULL<<free.size());++j)
                    assert((f.raw(f.undo(base ^ (j<<P),a)+f.g)&mask(P-a))==right);
            } else {
                if (n==64) break;
                U flips=sample ^ ((sample+f.g)&f.m);
                base=sample&flips;
                for (int i=0;i<n;++i) if (!(flips>>i&1)) free.push_back(1ULL<<i);
            }
            int star=0;
            int r=cube_quotient(f,M,base,free,family<2,candidates,solutions,star);
            full_stars+=star==n;
            weakest_star=std::min(star,weakest_star);
            minr=std::min(r,minr); maxr=std::max(r,maxr);
            minh=std::min(minh,int(free.size())); maxh=std::max(maxh,int(free.size()));
        }
        if (n!=64 || family<2)
            std::cout<<n<<','<<family<<','<<trials<<','<<minh<<','<<maxh<<','<<minr<<','
                     <<maxr<<','<<candidates<<','<<solutions<<','<<full_stars<<','<<weakest_star<<'\n';
    }
}

void instance(char mode,int n,int a,int b,U k1,U k2,U g,int family,U salt,
              int p,int q,int origin,const Axes& axes) {
    Mixer f{n,a,b,mask(n),k1,k2,g};
    auto M=make_matrix(n,family,salt,p==n ? n : p-b);
    U target=randword(salt)&f.m, plant=randword(salt)&f.m;
    if (family!=2) target=M({f.H(plant+g),f.H(plant)});
    Words oracle;
    int h = n-std::countr_zero(g);
    U r = mode=='H' ? n-h-a : 0;
    U expectedD = mode=='H' ? 1ULL<<h : 0;
    std::vector<bool> diffs(expectedD);
    int top=n-a-b;
    U cosetmask=top>0 ? mask(top) : 0, pivot=1ULL<<(n-1);
    U d2_or=0, d2_and=f.m, xx_or=0, xx_and=f.m;
    bool audit=mode=='C' || (mode=='F' && family==0);
    std::vector<bool> orbit(audit ? f.m+1 : 0);
    for (U u=0;u<=f.m;++u) {
        U x=f.H(u), xh=f.H(u+g);
        if (M({xh,x})==target) oracle.push_back(u);
        if (mode=='H') {
            U D=(f.raw(u+g)-f.raw(u)) & f.m;
            U delta=(D-g+((expectedD-1)<<r)) & f.m;
            assert((delta & mask(r+1))==0 && (delta>>(r+1))<expectedD);
            diffs[delta>>(r+1)]=true;
        }
        if (mode=='V') {
            U exponent=n-h-a;
            U D=(f.raw(u+g)-f.raw(u))&f.m;
            assert((D & mask(exponent+1))==(1ULL<<exponent));
            U E=(D-g)&f.m;
            assert(std::min(E,(-E)&f.m)<=2*mask(n-a));
        }
        if (audit && top>0) {
            U coordinate=(u & mask(a+b)) | ((x & cosetmask)<<(a+b));
            assert(!orbit[coordinate]);
            orbit[coordinate]=true;
            U free=f.m^(u^((u+g)&f.m));
            U e=free&0x5555555555555555ULL, z=free^e;
            auto middle=[&](U v){return (f.raw(v+g)-f.raw(v))*k1;};
            assert(((middle(u^e^z)-middle(u^e)-middle(u^z)+middle(u))&f.m)==0);
        }
        if (top>0) {
            assert(((x^f.H(u+pivot))&cosetmask)==(1ULL<<(top-1)));
            if (top>=2) {
                U z=f.H(u+(pivot>>1)), w=f.H(u+pivot), v=f.H(u+pivot+(pivot>>1));
                U d=(v-w-z+x)&f.m, xx=v^w^z^x;
                d2_or|=d; d2_and&=d; xx_or|=xx; xx_and&=xx;
                assert(((d|xx)&cosetmask)==0);
            }
        }
    }
    if (mode=='H') assert(std::all_of(diffs.begin(),diffs.end(),[](bool v){return v;}));
    Counts count;
    Words ans=mode=='F' || mode=='S' ? forward(f,M,target,p,q,count,mode=='S')
                                     : high_stride(f,M,target,p,origin,axes,count);
    std::sort(ans.begin(),ans.end());
    assert(ans==oracle);
    std::cout<<mode<<','<<n<<','<<family<<','<<a<<','<<b<<','<<p<<','<<q<<','<<count.outer
             <<','<<count.leaves<<','<<ans.size()<<','<<expectedD<<','
             <<(d2_or&~d2_and)<<','<<(xx_or&~xx_and)<<'\n';
}

int main(int argc,char** argv) {
    if (argc>1 && std::string(argv[1])=="cubes") {
        std::cout<<"n,cube,trials,min_free,max_free,min_split_rows,max_split_rows,planted_candidates,solutions,full_stars,min_star_rank\n";
        if (argc==3) cubes(std::stoi(argv[2]));
        else {for (int n=12;n<=24;++n) cubes(n); cubes(64);}
        return 0;
    }
    std::cout<<"method,n,matrix,a,b,P_or_k,Q,labels_or_anchors,checked,solutions,D_values,mixed_arith_vary,mixed_xor_vary\n";
    char mode;
    int n,a,b,family,p,q,origin,dim;
    U k1,k2,g,salt;
    while (std::cin>>mode>>n>>a>>b>>k1>>k2>>g>>family>>salt>>p>>q>>origin>>dim) {
        Axes axes(dim);
        for (auto& [coef,radius]:axes) std::cin>>coef>>radius;
        instance(mode,n,a,b,k1,k2,g,family,salt,p,q,origin,axes);
    }
    return 0;
}

