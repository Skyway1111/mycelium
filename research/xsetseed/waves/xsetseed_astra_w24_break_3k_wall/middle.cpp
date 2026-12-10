// C++20. Input is serialized by verify.py. The syndrome columns can be arbitrary.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
using W = std::uint64_t;
using std::vector;
W low(unsigned k) { return k == 64 ? ~W(0) : (W(1) << k) - 1; }
W entries(std::size_t k) {
    if (k>=64) throw std::length_error("2^64 entries exceed a native list counter");
    return W(1)<<k;
}
W invOdd(W x) {
    W t = x;
    for (unsigned i = 0; i < 6; ++i) t *= 2 - x*t;
    return t;
}
W unshift(W x, unsigned s) {
    for (; s < 64; s *= 2) x ^= x >> s;
    return x;
}
struct Pair {
    W l{}, r{};
    Pair operator^(Pair b) const { return {l^b.l,r^b.r}; }
};
struct Span {
    std::array<W,64> pivot{};
    std::array<Pair,64> witness{};
    vector<Pair> kernel;
    W activePivots{};
    std::pair<W,Pair> reduce(W v) const {
        Pair w{};
        while (W live = v & activePivots) {
            unsigned i=std::bit_width(live)-1;
            v^=pivot[i]; w=w^witness[i];
        }
        return {v,w};
    }
    void add(W col, Pair word) {
        auto [v,w] = reduce(col);
        word = word ^ w;
        if (!v) kernel.push_back(word);
        else {
            unsigned i = std::bit_width(v)-1;
            pivot[i] = v; witness[i] = word; activePivots |= W(1)<<i;
        }
    }
};
struct Projection {
    vector<std::tuple<unsigned,unsigned,unsigned>> runs;
    vector<unsigned> seams;
    unsigned bits{};
    W mask{}, wordMask{};
    Projection(unsigned n, unsigned b, unsigned p) : wordMask(low(n)) {
        unsigned start = 0, width = 0;
        for (unsigned i = 0; i <= n; ++i) {
            bool ok = i < n;
            for (unsigned j=i; j<n; j+=b) if (j>=p) ok=false;
            if (ok) {
                if (width++ == 0) start=i;
            } else if (width) {
                runs.emplace_back(start,width,bits);
                if (start) seams.push_back(bits);
                bits+=width; width=0;
            }
        }
        mask=low(bits);
    }
    W pack(W v) const {
        W t=0;
        for (auto [s,len,d]:runs) t |= ((v>>s)&low(len))<<d;
        return t;
    }
    W oddPack(W v) const {
        v &= wordMask;
        W neg=(-v)&wordMask;
        return v<=neg ? pack(v) : (-pack(neg))&mask;
    }
    vector<W> corrections(int radius) const {
        vector<W> out{0};
        for (unsigned s:seams) {
            vector<W> next;
            for (W t:out) for (int d=-radius; d<=radius; ++d)
                next.push_back((t+W(d)*(W(1)<<s))&mask);
            std::sort(next.begin(),next.end());
            next.erase(std::unique(next.begin(),next.end()),next.end());
            out.swap(next);
        }
        return out;
    }
};
// Enumerate the modular image, then dilate one seam at a time in linear time.
vector<W> palette(const Projection& p, W k1, unsigned h, int j) {
    if (p.bits >= 29 || h >= 60) throw std::runtime_error("explicit palette too large");
    W size=p.mask+1, reach=W(j)<<h;
    vector<unsigned char> marked(size,0);
    W countMarked=0;
    for (W z=0; z<=reach && countMarked<size; ++z) {
        W tag=p.oddPack(k1*z);
        for (W t : {tag,(-tag)&p.mask}) if (!marked[t]) { marked[t]=1; ++countMarked; }
    }
    int radius=12*j-4;
    for (unsigned d:p.seams) {
        W step=W(1)<<d, period=size/step;
        vector<unsigned char> expanded(size,0);
        for (W base=0; base<step; ++base) {
            if (W(2*radius+1)>=period) {
                bool any=false;
                for (W pos=base; pos<size; pos+=step) any |= bool(marked[pos]);
                if (any) for (W pos=base; pos<size; pos+=step) expanded[pos]=1;
            } else {
                int count=0;
                for (int i=-radius; i<=radius; ++i) count+=marked[(base+W(i)*step)&p.mask];
                for (W pos=base; pos<size; pos+=step) {
                    expanded[pos]=(count!=0);
                    count+=marked[(pos+W(radius+1)*step)&p.mask];
                    count-=marked[(pos-W(radius)*step)&p.mask];
                }
            }
        }
        marked.swap(expanded);
    }
    vector<W> out;
    for (W i=0; i<size; ++i) if (marked[i]) out.push_back(i);
    return out;
}
struct Centers {
    vector<W> owner;
    vector<vector<W>> neighbors;
    Centers(const Projection& p, W k1, unsigned h) {
        auto p2=palette(p,k1,h,2), p5=palette(p,k1,h,5);
        owner.assign(p.mask+1,~W(0));
        vector<W> centers;
        for (W i=0; i<=p.mask; ++i) if (owner[i]==~W(0)) {
            centers.push_back(i);
            for (W d:p2) {
                W t=(i+d)&p.mask;
                if (owner[t]==~W(0)) owner[t]=i;
            }
        }
        neighbors.resize(p.mask+1);
        for (W i:centers) for (W d:p5) {
            W t=(i+d)&p.mask;
            if (owner[t]==t) neighbors[i].push_back(t);
        }
    }
};
struct Rec { W tag, x, syn; };
struct Item { W tag,id; };
bool tagOrder(const Item& a,const Item& b) { return a.tag<b.tag; }
// Cyclic Schroeppel-Shamir stream. Equal keys occupy one range per heap row.
struct Range { std::size_t row,start,count; };
struct Stream {
    const vector<Item>& rows;
    const vector<Item>& cols;
    bool swapped;
    W shift,mask;
    using Node=std::tuple<W,std::size_t,std::size_t,std::size_t>;
    std::priority_queue<Node,vector<Node>,std::greater<Node>> heap;
    Stream(const vector<Item>& a,const vector<Item>& b,W s,W m)
        :rows(a.size()<b.size()?a:b),cols(a.size()<b.size()?b:a),
         swapped(a.size()>=b.size()),shift(s),mask(m) {
        for (std::size_t r=0; r<rows.size(); ++r) {
            W off=(rows[r].tag+shift)&mask;
            auto it=std::lower_bound(cols.begin(),cols.end(),Item{(-off)&mask,0},tagOrder);
            std::size_t j=std::size_t(it-cols.begin())%cols.size();
            heap.emplace((cols[j].tag+off)&mask,r,j,cols.size());
        }
    }
    W key() const { return std::get<0>(heap.top()); }
    vector<Range> pop() {
        W k=key();
        vector<Range> group;
        while (!heap.empty() && key()==k) {
            auto [tag,r,j,left]=heap.top(); heap.pop();
            std::size_t start=j, equal=0;
            // All equal columns are contiguous in the sorted cyclic sequence.
            auto end=std::upper_bound(cols.begin()+j,cols.end(),cols[j],tagOrder);
            equal=std::min(left,std::size_t(end-(cols.begin()+j)));
            group.push_back({r,start,equal});
            j=(j+equal)%cols.size();
            if (left>equal) heap.emplace((rows[r].tag+shift+cols[j].tag)&mask,r,j,left-equal);
        }
        return group;
    }
    std::pair<W,W> ids(Range r,std::size_t j) const {
        W a=rows[r.row].id, b=cols[(r.start+j)%cols.size()].id;
        return swapped ? std::pair{b,a} : std::pair{a,b};
    }
};
struct Instance {
    unsigned n,p,h0,hl,hr;
    W k1,k2,g,target,start;
    std::array<W,2> active,base;
    std::array<vector<W>,2> columns;
};
struct Solver {
    Instance z;
    W mask,i1,j2,checks=0,prefixes=0;
    unsigned a,b;
    Projection pr;
    Span span;
    vector<W> answers;
    Solver(Instance in):z(std::move(in)),mask(low(z.n)),i1(invOdd(z.k1)),j2(invOdd(z.k2)),
        a((30*z.n+32)/64),b((27*z.n+32)/64),pr(z.n,b,z.p) {
        for (int side=0;side<2;++side) for (unsigned i=z.p;i<z.n;++i)
            if (z.active[side]>>i&1)
                span.add(z.columns[side][i],side?Pair{0,W(1)<<i}:Pair{W(1)<<i,0});
    }
    W syndrome(int side,W x) const {
        W s=0;
        while (x) { unsigned i=std::countr_zero(x); s^=z.columns[side][i]; x&=x-1; }
        return s;
    }
    vector<Rec> records(int side,W x,const vector<Pair>& dirs,const vector<W>& synDirs) {
        W size=entries(dirs.size()), syn=syndrome(side,x);
        vector<Rec> out;
        out.reserve(size);
        for (W t=0;t<size;++t) {
            if (t) {
                unsigned j=std::countr_zero(t);
                x^=side?dirs[j].r:dirs[j].l; syn^=synDirs[j];
            }
            out.push_back({pr.pack(unshift(j2*x&mask,b)),x,syn});
        }
        prefixes+=out.size();
        return out;
    }
    void lift(const Rec& l,const Rec& r,W dl,W dr) {
        auto [rest,offset]=span.reduce(z.target^l.syn^r.syn);
        if (rest) throw std::logic_error("inconsistent quotient");
        Pair x=Pair{l.x,r.x}^offset;
        W len=entries(span.kernel.size());
        for (W t=0;t<len;++t) {
            if (t) x=x^span.kernel[std::countr_zero(t)];
            ++checks;
            W vl=(unshift((j2*x.l)&mask,b)*i1)&mask;
            W vh=(unshift((j2*x.r)&mask,b)*i1)&mask;
            W d=(vh-vl-z.start)&mask;
            if ((d>>(z.h0+z.hl))!=dr || ((d>>z.h0)&low(z.hl))!=dl) continue;
            W u=unshift(vl,a);
            if (((unshift(vh,a)-u)&mask)==z.g) answers.push_back(u);
        }
    }
    void run() {
        std::array<Span,2> lowSpace;
        std::array<vector<W>,2> synDirs;
        Span common;
        for (unsigned side=0; side<2; ++side) {
            for (unsigned i=0;i<z.p;++i) if ((z.active[side]>>i)&1) {
                W q=span.reduce(z.columns[side][i]).first;
                lowSpace[side].add(q,side?Pair{0,W(1)<<i}:Pair{W(1)<<i,0});
            }
            for (auto d:lowSpace[side].kernel) synDirs[side].push_back(syndrome(side,side?d.r:d.l));
            for (unsigned i=0;i<z.n;++i) if (lowSpace[side].pivot[i])
                common.add(lowSpace[side].pivot[i],lowSpace[side].witness[i]);
        }
        Pair fixed={z.base[0]&~z.active[0],z.base[1]&~z.active[1]};
        W needed=span.reduce(z.target^syndrome(0,fixed.l)^syndrome(1,fixed.r)).first;
        auto [inconsistent,one]=common.reduce(needed);
        if (inconsistent) return;
        Pair base=fixed^one;
        vector<Item> dl,dr;
        for (W i=0;i<(W(1)<<z.hl);++i)
            dl.push_back({pr.pack(z.k1*(z.start+(i<<z.h0))&mask),i});
        for (W i=0;i<(W(1)<<z.hr);++i)
            dr.push_back({(-pr.pack(z.k1*(i<<(z.h0+z.hl))&mask))&pr.mask,i});
        std::sort(dl.begin(),dl.end(),tagOrder);
        std::sort(dr.begin(),dr.end(),tagOrder);
        vector<W> corrections=pr.corrections(z.hr?2:1);
        std::optional<Centers> centers;
        if (z.h0) centers.emplace(pr,z.k1,z.h0);
        for (W t=0;t<(entries(common.kernel.size()));++t) {
            if (t) base=base^common.kernel[std::countr_zero(t)];
            auto l=records(0,base.l,lowSpace[0].kernel,synDirs[0]);
            auto r=records(1,base.r,lowSpace[1].kernel,synDirs[1]);
            const std::size_t le=l.size(),re=r.size();
            if (centers) {
                using Entry=std::tuple<W,std::size_t,W>;
                vector<Entry> stored;
                for (std::size_t i=0;i<le;++i) for (auto d:dl)
                    stored.emplace_back(centers->owner[(l[i].tag+d.tag)&pr.mask],i,d.id);
                std::sort(stored.begin(),stored.end());
                for (std::size_t j=0;j<re;++j) for (auto d:dr)
                    for (W near:centers->neighbors[centers->owner[(r[j].tag+d.tag)&pr.mask]]) {
                        auto it=std::lower_bound(stored.begin(),stored.end(),Entry{near,0,0});
                        while (it!=stored.end() && std::get<0>(*it)==near) {
                            auto [c,i,v]=*it++; lift(l[i],r[j],v,d.id);
                        }
                    }
            } else {
                vector<Item> la,ra;
                for (std::size_t i=0;i<le;++i) la.push_back({l[i].tag,i});
                for (std::size_t i=0;i<re;++i) ra.push_back({r[i].tag,i});
                std::sort(la.begin(),la.end(),tagOrder);
                std::sort(ra.begin(),ra.end(),tagOrder);
                if (dr.size()==1) {
                    for (auto x:la) for (auto d:dl) for (W c:corrections) {
                        W want=(x.tag+d.tag+c-dr[0].tag)&pr.mask;
                        auto it=std::lower_bound(ra.begin(),ra.end(),Item{want,0},tagOrder);
                        while (it!=ra.end() && it->tag==want) lift(l[x.id],r[(it++)->id],d.id,0);
                    }
                    continue;
                }
                for (W c:corrections) {
                    Stream left(la,dl,c,pr.mask),right(ra,dr,0,pr.mask);
                    while (!left.heap.empty() && !right.heap.empty()) {
                        if (left.key()<right.key()) { left.pop(); continue; }
                        if (right.key()<left.key()) { right.pop(); continue; }
                        auto lg=left.pop(),rg=right.pop();
                        for (auto lr:lg) for (std::size_t i=0;i<lr.count;++i) {
                            auto [li,ld]=left.ids(lr,i);
                            for (auto rr:rg) for (std::size_t j=0;j<rr.count;++j) {
                                auto [ri,rd]=right.ids(rr,j); lift(l[li],r[ri],ld,rd);
                            }
                        }
                    }
                }
            }
        }
        std::sort(answers.begin(),answers.end());
    }
};
// Eliminate columns inside each disjoint support first, then solve on their images.
void localized(Solver& sol,unsigned blocks) {
    const auto& z=sol.z;
    std::array<Span,4> local;
    Span global;
    Pair base={z.base[0]&~z.active[0],z.base[1]&~z.active[1]};
    for (unsigned side=0;side<2;++side) for (unsigned i=0;i<z.n;++i) {
        unsigned group= side==0 ? unsigned(i>=z.n/2) : 2+unsigned(blocks==4 && i>=z.n/2);
        if ((z.active[side]>>i)&1)
            local[group].add(z.columns[side][i],side?Pair{0,W(1)<<i}:Pair{W(1)<<i,0});
    }
    for (unsigned q=0;q<blocks;++q) for (unsigned i=0;i<z.n;++i)
        if (local[q].pivot[i]) global.add(local[q].pivot[i],local[q].witness[i]);
    auto [res,one]=global.reduce(z.target^sol.syndrome(0,base.l)^sol.syndrome(1,base.r));
    if (res) return;
    Pair center=base^one;
    std::array<vector<Pair>,4> sums;
    for (W t=0;t<(entries(global.kernel.size()));++t) {
        if (t) center=center^global.kernel[std::countr_zero(t)];
        for (unsigned q=0;q<blocks;++q) {
            sums[q].clear();
            Pair delta{};
            for (W v=0;v<(entries(local[q].kernel.size()));++v) {
                if (v) delta=delta^local[q].kernel[std::countr_zero(v)];
                sums[q].push_back({sol.j2*((center.l^delta.l)-center.l),
                                   sol.j2*((center.r^delta.r)-center.r)});
            }
        }
        auto visit=[&](auto& self,unsigned q,W wl,W wr)->void {
            if (q!=blocks) {
                for (auto v:sums[q]) self(self,q+1,wl+v.l,wr+v.r);
                return;
            }
            ++sol.checks;
            W left=unshift(wl&sol.mask,sol.b)*sol.i1&sol.mask;
            W right=unshift(wr&sol.mask,sol.b)*sol.i1&sol.mask;
            W disp=(right-left-z.start)&sol.mask;
            W u=unshift(left,sol.a);
            if (disp<(W(1)<<(z.h0+z.hl+z.hr)) && ((unshift(right,sol.a)-u)&sol.mask)==z.g)
                sol.answers.push_back(u);
        };
        visit(visit,0,sol.j2*center.l,sol.j2*center.r);
    }
    std::sort(sol.answers.begin(),sol.answers.end());
}
int main(int argc,char** argv) {
    Instance z;
    if (!(std::cin>>z.n>>z.p>>z.h0>>z.hl>>z.hr>>z.k1>>z.k2>>z.g>>z.target>>z.start)) return 2;
    if (z.n<4 || z.n>64 || z.p>z.n || z.h0+z.hl+z.hr>=64 || !(z.k1&z.k2&1)) return 2;
    if (argc>2 || (argc==2 && std::string(argv[1])!="3" && std::string(argv[1])!="4")) return 2;
    for (int s=0;s<2;++s) {
        std::cin>>z.active[s]>>z.base[s];
        z.columns[s].resize(z.n);
        for (W& x:z.columns[s]) { std::cin>>x; if (x&~low(z.n)) return 2; }
        if ((z.active[s]|z.base[s])&~low(z.n)) return 2;
    }
    if (!std::cin || ((z.g|z.target)&~low(z.n))) return 2;
    Solver solver(std::move(z));
    if (argc==2) localized(solver,static_cast<unsigned>(std::stoi(argv[1])));
    else solver.run();
    std::cout<<solver.prefixes<<" "<<solver.checks<<" "<<solver.answers.size()<<"\n";
    for (W u:solver.answers) std::cout<<u<<"\n";
}
