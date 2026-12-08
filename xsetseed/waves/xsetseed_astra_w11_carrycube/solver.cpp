// All-solution checks for the partial-trace affine relaxation and exact offset fibers.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <stdexcept>
#include <vector>
using W = uint32_t;
using Count = uint64_t;
using Words = std::vector<W>;
constexpr W bit(int i) { return W{1} << i; }
constexpr W low(int n) { return bit(n)-1; }
W shiftxor(W x,int s) { return x^(x>>s); }

struct Map {
    std::array<std::array<W,256>,3> bytes{};
    explicit Map(const Words& col) {
        for (int j=0;j<int(col.size());++j)
            for (int v=0;v<256;++v)
                if ((v>>(j%8))&1) bytes[j/8][v]^=col[j];
    }
    W operator()(W v) const {
        return bytes[0][v&255]^bytes[1][(v>>8)&255]^bytes[2][v>>16];
    }
};

Words invertible(int n,std::mt19937& rng) {
    Words v(n);
    for (int i=0;i<n;++i) v[i]=bit(i);
    for (int i=0;i<10*n;++i) {
        int x=rng()%n, y=rng()%(n-1);
        v[x]^=v[y+(y>=x)];
    }
    return v;
}

struct Problem {
    int n,a,b;
    W mask,g,k1,k2,t;
    Map left,right;
    W linear(W u) const { return shiftxor(shiftxor(u,a),b); }
    W f(W u) const {
        W y=k1*shiftxor(u,a)&mask;
        return k2*shiftxor(y,b)&mask;
    }
    W observe(W u) const { return left(f(u))^right(f((u+g)&mask)); }
};

struct Basis {
    std::array<W,24> piv{}, witness{};
    Words kernel;
    int rank=0;
    // Gauss-reduce a syndrome and propagate the corresponding raw seed.
    void solve(W& value,W& z) const {
        for (int j=int(std::bit_width(value))-1;j>=0;--j)
            if (value&bit(j)) { value^=piv[j]; z^=witness[j]; }
    }
    W project(W v) const { W z=0; solve(v,z); return v; }
    void add(W v,W z=0) {
        solve(v,z);
        if (v) {
            int j=std::bit_width(v)-1;
            piv[j]=v; witness[j]=z; ++rank;
        } else if (z) kernel.push_back(z);
    }
};

template<typename Fn>
void trace(const Problem& p,int len,Fn visit) {
    auto walk=[&](auto&& next,int i,int c,W base,W free,W carries)->void {
        if (i==len) {
            visit(base, free|(p.mask^low(len)), p.g^(carries&p.mask));
            return;
        }
        if (((p.g>>i)&1)==W(c)) {
            next(next,i+1,c,base,free|bit(i),carries|(W(c)<<(i+1)));
        } else {
            next(next,i+1,0,base,free,carries);
            next(next,i+1,1,base|bit(i),free,carries|bit(i+1));
        }
    };
    walk(walk,0,0,0,0,0);
}

Words brute(const Problem& p) {
    Words roots;
    for (W u=0;u<=p.mask;++u)
        if (p.observe(u)==p.t) roots.push_back(u);
    return roots;
}

struct Run {
    Words roots;
    Count cells=0, leaves=0, offsets=0;
    int cut=0, error=0;
};

Run fibers(const Problem& p) {
    Run run;
    run.cut=p.n;
    int precision=p.b+(p.n-p.b)/2;
    trace(p,p.n,[&](W base,W free,W B) {
        ++run.cells;
        W P=shiftxor(B,p.a);
        W visible=P&low(precision-1);
        W active=free&(visible|(visible<<p.a));
        W rest=free^active;
        W delta0=p.k1*(P-2*(shiftxor(base,p.a)&P))&p.mask;
        std::array<W,24> coeff{};
        for (W tmp=free;tmp;tmp&=tmp-1) {
            W b=tmp&-tmp;
            coeff[std::countr_zero(b)]=p.k1*(P-2*(shiftxor(base|b,p.a)&P))-delta0;
        }
        // Each outer choice names exactly one coarse-offset class in this trace.
        for (W z=0;;z=(z-active)&active) {
            ++run.offsets;
            W coarse=delta0;
            for (W tmp=z;tmp;tmp&=tmp-1) coarse+=coeff[std::countr_zero(tmp)];
            W delta=coarse, prev=0;
            for (W sub=0;;sub=(sub-rest)&rest) {
                for (W tmp=sub^prev;tmp;tmp&=tmp-1) {
                    W c=coeff[std::countr_zero(tmp)];
                    delta+=(tmp&-tmp&sub)?c:-c;
                }
                prev=sub;
                W u=base|z|sub, yl=p.k1*shiftxor(u,p.a)&p.mask, yh=(yl+delta)&p.mask;
                assert(((delta^coarse)&low(precision))==0);
                assert(yh==(p.k1*shiftxor((u+p.g)&p.mask,p.a)&p.mask));
                W s=p.left(p.k2*shiftxor(yl,p.b)&p.mask)^p.right(p.k2*shiftxor(yh,p.b)&p.mask);
                ++run.leaves;
                if (s==p.t) run.roots.push_back(u);
                if (sub==rest) break;
            }
            if (z==active) break;
        }
    });
    return run;
}

struct Pair { W left,right; };

Run refined(const Problem& p) {
    Run run;
    run.cut=p.n;
    trace(p,p.n,[&](W base,W free,W B) {
        W middle=low(p.a)<<p.a;
        W pins=free&((free<<p.a)|(free>>p.a))&middle;
        W rest=free^pins;
        for (W assignment=0;;assignment=(assignment-pins)&pins) {
            ++run.cells;
            W u0=base|assignment;
            W vl=shiftxor(u0,p.a), vh=shiftxor(u0^B,p.a);
            std::array<std::vector<Pair>,2> lists;
            std::array<Words,2> seeds;
            for (int side=0;side<2;++side) {
                lists[side].push_back(side?Pair{0,0}:Pair{p.k1*vl,p.k1*vh});
                seeds[side].push_back(side?0:u0);
            }
            int k=0;
            for (W rem=rest;rem;rem&=rem-1,++k) {
                int side=k%2;
                W b=rem&-rem, flip=shiftxor(b,p.a);
                Pair c{p.k1*((vl^flip)-vl),p.k1*((vh^flip)-vh)};
                auto& list=lists[side];
                for (size_t j=0,end=list.size();j<end;++j) {
                    list.push_back({list[j].left+c.left,list[j].right+c.right});
                    seeds[side].push_back(seeds[side][j]|b);
                }
            }
            run.offsets+=lists[0].size()+lists[1].size();
            for (size_t i=0;i<lists[0].size();++i) for (size_t j=0;j<lists[1].size();++j) {
                auto l=lists[0][i],h=lists[1][j];
                W yl=(l.left+h.left)&p.mask, yh=(l.right+h.right)&p.mask;
                W u=seeds[0][i]|seeds[1][j];
                assert(yl==(p.k1*shiftxor(u,p.a)&p.mask));
                assert(yh==(p.k1*shiftxor((u+p.g)&p.mask,p.a)&p.mask));
                W obs=p.left(p.k2*shiftxor(yl,p.b)&p.mask)^p.right(p.k2*shiftxor(yh,p.b)&p.mask);
                ++run.leaves;
                if (obs==p.t) run.roots.push_back(u);
            }
            if (assignment==pins) break;
        }
    });
    return run;
}

struct Band { int lo,hi,side; };
struct BandEntry { W seed,yl,yh; };

Run bands(const Problem& p) {
    int best=0, gap=p.n;
    for (int split=1;split<p.a;++split) {
        int count=0;
        for (int i=0;i<p.n;++i) count+=(i%p.a<split);
        if (std::abs(p.n-2*count)<gap) {gap=std::abs(p.n-2*count); best=split;}
    }
    std::vector<Band> ranges;
    W raw_mask[2]{};
    for (int i=0;i<p.n;++i) {
        int side=i%p.a>=best;
        if (i==0||side!=ranges.back().side) ranges.push_back({i,i,side});
        ranges.back().hi=i+1;
        raw_mask[side]|=bit(i);
    }
    Run run;
    run.cut=best;
    for (W inter=0;inter<bit(ranges.size()-1);++inter) {
        W cin=inter<<1;
        std::array<std::vector<BandEntry>,2> lists;
        for (int side=0;side<2;++side) {
            W mask=raw_mask[side];
            for (W u=0;;u=(u-mask)&mask) {
                W uh=0;
                bool ok=true;
                for (size_t j=0;j<ranges.size();++j) {
                    auto [lo,hi,k]=ranges[j];
                    if (side!=k) continue;
                    W span=low(hi-lo);
                    W v=((u>>lo)&span)+((p.g>>lo)&span)+((cin>>j)&1);
                    if (hi<p.n && (v>>(hi-lo))!=((cin>>(j+1))&1)) {ok=false;break;}
                    uh|=(v&span)<<lo;
                }
                if (ok) lists[side].push_back({u,p.k1*shiftxor(u,p.a),p.k1*shiftxor(uh,p.a)});
                if (u==mask) break;
            }
            run.offsets+=lists[side].size();
        }
        ++run.cells;
        for (auto l:lists[0]) for (auto h:lists[1]) {
            W u=l.seed|h.seed,yl=(l.yl+h.yl)&p.mask,yh=(l.yh+h.yh)&p.mask;
            assert(yl==(p.k1*shiftxor(u,p.a)&p.mask));
            assert(yh==(p.k1*shiftxor((u+p.g)&p.mask,p.a)&p.mask));
            W obs=p.left(p.k2*shiftxor(yl,p.b)&p.mask)^p.right(p.k2*shiftxor(yh,p.b)&p.mask);
            if (obs==p.t) run.roots.push_back(u);
            ++run.leaves;
        }
    }
    assert(run.leaves==bit(p.n));
    return run;
}

struct Sign {
    int high;
    bool minus;
};
Sign approximation(W k,int n) {
    int pos=std::min<int>(std::countr_zero(k-1),n);
    int neg=std::min<int>(std::countr_zero(k+1),n);
    return {n-std::max(pos,neg),neg>pos};
}

Basis errors(const Problem& p,int cut,Sign s1,Sign s2) {
    Basis e;
    for (int j=p.n-s1.high;j<p.n;++j) {
        W w=shiftxor(bit(j),p.b);
        e.add(p.left(w)); e.add(p.right(w));
    }
    for (int j=p.n-s2.high;j<p.n;++j) {
        e.add(p.left(bit(j))); e.add(p.right(bit(j)));
    }
    for (int j=cut+1;j<p.n;++j) e.add(p.right(p.linear(bit(j))));
    return e;
}

Words corrections(const Problem& p,const Basis& e,Sign s1,Sign s2) {
    Words cur{0};
    for (int stage=0;stage<4;++stage) {
        bool first=stage<2;
        if (!(first?s1:s2).minus) continue;
        Words next=cur;
        for (int i=0;i<p.n-1;++i) {
            W suffix=p.mask^low(i+1);
            if (first) suffix=shiftxor(suffix,p.b);
            W out=e.project(stage%2?p.right(suffix):p.left(suffix));
            for (W v:cur) next.push_back(v^out);
        }
        std::sort(next.begin(),next.end());
        next.erase(std::unique(next.begin(),next.end()),next.end());
        cur.swap(next);
    }
    return cur;
}

Run relaxation(const Problem& p) {
    auto s1=approximation(p.k1,p.n),s2=approximation(p.k2,p.n);
    Count x=1,y=0,best=~Count{};
    Run run;
    // Exact prefix count and nuisance rank, independent of the target.
    for (int cut=0;cut<=p.n;++cut) {
        auto e=errors(p,cut,s1,s2);
        Count cost=x+y+(Count{1}<<e.rank);
        if (cost<best) { best=cost; run.cut=cut; run.error=e.rank; }
        if ((p.g>>cut)&1) y+=x; else x+=y;
    }
    auto e=errors(p,run.cut,s1,s2);
    auto offsets=corrections(p,e,s1,s2);
    run.offsets=offsets.size();
    std::array<W,24> col{};
    for (int i=0;i<p.n;++i) {
        W w=p.linear(bit(i));
        col[i]=e.project(p.left(w)^p.right(w));
    }
    trace(p,run.cut,[&](W base,W free,W B) {
        ++run.cells;
        W rhs=e.project(p.t^p.left(p.linear(base))^p.right(p.linear(base^B)));
        Basis input;
        for (W v=free;v;v&=v-1)
            input.add(col[std::countr_zero(v)],v&-v);
        for (W offset:offsets) {
            W v=rhs^offset, u=base;
            input.solve(v,u);
            if (v) continue;
            for (W idx=0, end=bit(input.kernel.size());idx<end;++idx) {
                if (idx) u^=input.kernel[std::countr_zero(idx)];
                ++run.leaves;
                if (p.observe(u)==p.t) run.roots.push_back(u);
            }
        }
    });
    return run;
}

void prefix_check(int n) {
    int a=(30*n+32)/64, b=(27*n+32)/64;
    W mask=low(n), g=0x55555555&mask;
    Problem p{n,a,b,mask,g,mask,0x133111ebu&mask,0,Map({}),Map({})};
    Words left(bit(b)),right(bit(b));
    Count incidence=0, pivot_sum=0, weighted_lost=0;
    W stamp=0;
    trace(p,n,[&](W base,W free,W B) {
        ++stamp;
        W distinct_pivots=0;
        for (W bits=free;bits;bits&=bits-1) {
            W col=p.linear(bits&-bits);
            distinct_pivots|=col&-col;
        }
        int pivot_rank=std::popcount(distinct_pivots);
        pivot_sum+=bit(pivot_rank);
        weighted_lost+=Count(bit(std::popcount(free)))*(std::popcount(free)-pivot_rank);
        W l=0,h=0;
        for (W z=0;;z=(z-free)&free) {
            W u=base|z, xl=p.f(u)&low(b), xh=p.f(u^B)&low(b);
            if (left[xl]!=stamp) {left[xl]=stamp; ++l;}
            if (right[xh]!=stamp) {right[xh]=stamp; ++h;}
            if (z==free) break;
        }
        assert(Count(std::min(l,h))*(n+1)>=bit(pivot_rank));
        incidence+=std::min(l,h);
    });
    std::cout<<n<<','<<stamp<<','<<incidence<<','<<pivot_sum<<','<<weighted_lost<<'\n';
}

int main(int argc,char** argv) {
    if (argc>1 && std::string(argv[1])=="prefix") {
        std::cout<<"n,cubes,min_prefixes,pivot_sum,seed_weighted_lost\n";
        for (int n=12;n<=24;++n) prefix_check(n);
        return 0;
    }
    int first=argc>1?std::stoi(argv[1]):12;
    int last=argc>1?first:24;
    if (first<12 || last>24 || argc>2) throw std::invalid_argument("expected one width from 12 through 24");
    std::cout<<"n,case,method,cut,error_rank,cells,offsets,leaves,hits\n";
    for (int n=first;n<=last;++n) {
        for (int mode=0;mode<=8;++mode) {
            if (mode==7 && n!=12) continue;
            W mask=low(n), g=0x7f4a7c15&mask;
            if (mode%2) g=0x55555555&mask;
            std::mt19937 rng(110013+n*89+mode);
            W k1=0x1ce4e5b9&mask,k2=0x133111eb&mask;
            auto l=invertible(n,rng), r=invertible(n,rng);
            if (mode>=2 && mode<=7) {
                int h1=std::max(1,n/7),h2=std::max(1,n/6);
                k1=((mode==4||mode==6?mask:1)+((rng()|1u)<<(n-h1)))&mask;
                k2=((mode==5||mode==6?mask:1)+((rng()|1u)<<(n-h2)))&mask;
            }
            if (mode==3) {
                for (int i=0;i<n;++i) {
                    if (i%2) l[i]=0; else l[i]=bit(i);
                    if (i%2) r[i]=bit(i); else r[i]=0;
                }
            }
            if (mode==5) for (W& v:r) v=0;
            if (mode==6) r=l;
            if (mode==7) {r=l; g=0;}
            if (mode==8) {
                int valuation=(n%3==0)?n/2:1+n%5;
                g=((rng()|1u)<<valuation)&mask;
                k1=(rng()|1u)&mask;
                k2=(rng()|1u)&mask;
            }
            Problem p{n,(30*n+32)/64,(27*n+32)/64,mask,g,k1,k2,0,Map(l),Map(r)};
            p.t=mode==7?0:mode==0||mode==3||mode==6||(mode==8 && n%2)?p.observe(rng()&mask):rng()&mask;
            auto expected=brute(p);
            auto validate=[&](std::string method,Run result) {
                std::sort(result.roots.begin(),result.roots.end());
                if (result.roots!=expected) throw std::runtime_error("answer list differs");
                std::cout<<n<<','<<mode<<','<<method<<','<<result.cut<<','<<result.error
                         <<','<<result.cells<<','<<result.offsets<<','<<result.leaves<<','<<expected.size()<<'\n';
            };
            if (mode<2 || mode==8) {
                validate("fiber",fibers(p));
                validate("refined",refined(p));
                validate("bands",bands(p));
            }
            validate("affine",relaxation(p));
        }
    }
}
