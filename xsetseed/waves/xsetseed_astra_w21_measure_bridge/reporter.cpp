// The shared code supplies the word mixer, affine split and reciprocal lattice grid.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
namespace archive {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#include "../xsetseed_astra_w18_universal_lll/reporter.cpp"
#pragma GCC diagnostic pop
}
using namespace archive;

struct ProductInterval { int start, width; U down, up; };
struct ObservationChart {
    const Mixer& f;
    std::string kind;
    int cap, start, step, width, high;
    U den, scale, holes, erased;
    std::vector<ProductInterval> pieces;

    explicit ObservationChart(const Mixer& mixer): f(mixer) {
        int count;
        std::cin >> kind >> cap >> start >> step >> width >> high >> den >> scale
                 >> holes >> erased >> count;
        while(count--) {
            ProductInterval part;
            std::cin >> part.start >> part.width >> part.down >> part.up;
            pieces.push_back(part);
        }
    }
    U pack(U x) const {
        return gather(x, f.w.m ^ holes) | (gather(x, holes) << (f.w.n-std::popcount(holes)));
    }
    U unpack(U x) const {
        return subset(x, f.w.m ^ holes) | subset(x >> (f.w.n-std::popcount(holes)), holes);
    }
    Words anchors(U exterior) const {
        U base = f.i2*exterior & mask(cap), factor = f.i1*scale;
        if(kind=="joint") return {factor*(base & ~mask(high)) & mask(cap)};
        if(kind=="first") return {factor*(f.w.unshift(base,f.w.b) & mask(cap) & ~erased) & mask(cap)};
        Words result;
        const U limit=std::min(den, mask(width)+1);
        for(U i=0;i<limit;++i) for(U j=0;j<limit;++j) {
            U ref=base+f.i2*((i<<start)+(j<<(start+step)));
            Words corrected{ref & mask(cap)};
            for(ProductInterval part:pieces) {
                int end=part.start+part.width;
                if(end==cap) continue;
                U change=1ull<<end;
                size_t old=corrected.size();
                for(size_t k=0;k<old;++k) {
                    U value=corrected[k];
                    U digit=(value>>part.start)&mask(part.width);
                    if(part.up>mask(part.width)-digit) corrected.push_back((value+change)&mask(cap));
                    if(part.down>digit) corrected.push_back((value-change)&mask(cap));
                }
            }
            for(U w:corrected) {
                U lower=f.w.unshift(w,f.w.b) & mask(high) & ~erased;
                U upper=ref & mask(cap) & ~mask(high);
                result.push_back(factor*(lower|upper)&mask(cap));
            }
        }
        unique(result);
        return result;
    }
    void audit_word(U x, U visible) const {
        const U exterior=x & ~holes;
        const U y=f.middle(x), factor=f.i1*scale;
        const U base=f.i2*exterior;
        U actual;
        if(kind=="joint") {
            const U B=1ull<<f.w.b, r=f.i2&(B-1), t=(f.i2>>f.w.b)&(B-1);
            const U u=(x>>start)&mask(width), v=(x>>high)&mask(width);
            const U carry=(((base>>start)&(B-1))+r*u)/B;
            actual=base & ~mask(high);
            if((y-actual-(y&mask(high))-((t*u+r*v+carry)<<high))&f.w.m)
                throw std::logic_error("upper carry identity");
        } else if(kind=="bands") {
            U u=(x>>start)&mask(width),v=(x>>(start+step))&mask(width);
            U ref=f.i2*(exterior+((u%den)<<start)+((v%den)<<(start+step)));
            actual=(y&mask(high)&~erased)|(ref&mask(cap)&~mask(high));
            U retained=f.i2*den*(((u/den)<<start)+((v/den)<<(start+step)));
            if((y^(ref+retained))&mask(cap)&~mask(high))
                throw std::logic_error("retained raw progression");
        } else {
            actual=y & mask(cap) & ~erased;
            if(((factor*actual)^(factor*y))&visible) throw std::logic_error("invisible stride key");
        }
        Words values=anchors(exterior);
        if(!std::binary_search(values.begin(),values.end(),(factor*actual)&mask(cap)))
            throw std::logic_error("missing true unary phase");
    }
};

struct Factor {
    int pos, owner;
    U bits;
    Words differences;
};
struct Prefix {
    std::vector<Factor> factors;
    U fixed=0;
    Prefix() {
        int count;
        std::cin>>count;
        while(count--) {
            int pos,width,owner,size;
            std::cin>>pos>>width>>owner>>size;
            Factor f{pos,owner,mask(width),Words(size)};
            for(U& d:f.differences) std::cin>>d;
            fixed |= f.bits<<pos;
            factors.push_back(std::move(f));
        }
    }
    Words tags(bool right) const {
        Words values{0};
        for(const Factor& f:factors) if(f.owner==int(right)) {
            Words next;
            for(U prev:values) for(U d:f.differences) next.push_back(prev|(d<<f.pos));
            values.swap(next);
        }
        return values;
    }
    bool passes(U diff) const {
        for(const Factor& f:factors) if(!std::binary_search(f.differences.begin(),f.differences.end(),
            (diff>>f.pos)&f.bits)) return false;
        return true;
    }
};

int main() try {
    int n,span;
    U k1,k2,g,salt;
    std::string matrix,target_mode;
    std::cin>>n>>k1>>k2>>g>>span>>salt>>matrix>>target_mode;
    Mixer f{Model(n),k1,k2,g,inv(k1),inv(k2)};
    ObservationChart chart(f);
    Prefix prefix;
    WordGrid grid(chart.cap);
    int axes;
    std::cin>>axes;
    while(axes--) { U q,r; std::cin>>q>>r; grid.add(q,r); }
    Observation obs(n,matrix,0,0,salt);
    if(!std::cin) throw std::runtime_error("incomplete input");
    const bool audit=target_mode=="plant" || target_mode=="uniform";
    U planted=randword(salt)&f.w.m;
    U target=target_mode=="plant" ? obs(f.f(planted),f.f(planted+g))
             : audit ? randword(salt)&f.w.m : std::stoull(target_mode);
    if(audit) {
        U rng=salt;
        for(U i=0;i<(n<=13 ? 1ull<<n : 256);++i) chart.audit_word(n<=13?i:randword(rng)&f.w.m,prefix.fixed);
    }
    Affine fiber;
    for(int i=0;i<n;++i) {
        fiber.insert(obs.cols[0][i],{0,1ull<<i});
        fiber.insert(obs.cols[1][i],{1ull<<i,0});
    }
    if(int(fiber.null.size())!=n) throw std::runtime_error("observation row rank");
    auto packed=[&](Pair p){return Pair{chart.pack(p.h),chart.pack(p.l)};};
    Basis basis{};
    for(int i=0;i<n;++i) basis[i]=packed(fiber.null[i]);
    int k=std::popcount(chart.holes);
    Split split(n,k,basis);
    if(span<split.inner || span>n || span-split.inner>=64 || (audit&&span==64) || (!audit&&span!=n))
        throw std::runtime_error("section width");
    Pair root=packed(fiber.solve(target));
    if(span<n && target_mode=="plant") root=packed({f.f(planted+g),f.f(planted)})^at(split.axes,randword(salt)&mask(span));
    if(obs(chart.unpack(root.l),chart.unpack(root.h))!=target) throw std::logic_error("affine anchor");
    const size_t length=1ull<<(k-split.shared), common=1ull<<split.shared;
    std::vector<Pair> left(length),right(length),shared(common);
    for(size_t i=0;i<length;++i) {
        left[i]=at(split.axes,i<<split.shared);
        right[i]=at(split.axes,i<<k);
    }
    for(size_t i=0;i<common;++i) shared[i]=at(split.axes,i);
    std::unordered_map<U,Words> cache;
    auto lookup=[&](U packed_x)->const Words& {
        U key=packed_x&mask(n-k);
        if(cache.size()>65536) cache.clear();
        auto [it,added]=cache.try_emplace(key);
        if(added) it->second=chart.anchors(subset(key,f.w.m^chart.holes));
        return it->second;
    };
    Words left_tags=prefix.tags(false),right_tags=prefix.tags(true),answers;
    U records=0,checks=0,offset=chart.scale*g;
    std::vector<size_t> seen(length);
    for(U block=0;block<(1ull<<(span-split.inner));++block) {
        Pair base=root^at(split.axes,block<<split.inner);
        std::vector<Words> phases(length);
        size_t entries=0;
        for(size_t i=0;i<length;++i) { phases[i]=lookup(base.l^left[i].l); entries+=phases[i].size(); }
        records+=entries*left_tags.size();
        const bool scan=entries*left_tags.size()<=24;
        using Posting=std::pair<size_t,U>;
        std::map<WordGrid::Key,std::unordered_map<U,std::vector<Posting>>> table;
        if(!scan) for(size_t i=0;i<length;++i) for(U p:phases[i]) {
            auto& bucket=table[grid.key(p)];
            for(U d:left_tags) bucket[(p&prefix.fixed)^d].emplace_back(i,p);
        }
        std::fill(seen.begin(),seen.end(),length);
        for(size_t j=0;j<length;++j) {
            const Words& words=lookup(base.h^right[j].h);
            records+=words.size()*right_tags.size();
            auto accept=[&](size_t i) {
                if(seen[i]==j) return;
                seen[i]=j;
                for(Pair v:shared) {
                    Pair p=base^left[i]^right[j]^v;
                    U u=f.undo(chart.unpack(p.l)); ++checks;
                    if(f.f(u+g)==chart.unpack(p.h)) answers.push_back(u);
                }
            };
            for(U p:words) {
                U shifted=p-offset;
                if(scan) {
                    for(size_t i=0;i<length;++i) if(seen[i]!=j) for(U w:phases[i])
                        if(prefix.passes(w^p) && grid.passes(shifted-w)) {accept(i);break;}
                } else grid.neighbors(grid.key(shifted),[&](const auto& key) {
                    auto cell=table.find(key);
                    if(cell==table.end()) return;
                    for(U d:right_tags) {
                        auto list=cell->second.find((p&prefix.fixed)^d);
                        if(list!=cell->second.end()) for(auto [i,w]:list->second)
                            if(seen[i]!=j && grid.passes(shifted-w)) accept(i);
                    }
                });
            }
        }
    }
    std::sort(answers.begin(),answers.end());
    if(!audit) { for(U u:answers) std::cout<<u<<'\n'; return 0; }
    Words expected;
    for(U i=0;i<(1ull<<span);++i) {
        if(span==n) {
            if(obs(f.f(i),f.f(i+g))==target) expected.push_back(i);
        } else {
            Pair p=root^at(split.axes,i);
            U u=(f.undo(chart.unpack(p.h))-g)&f.w.m;
            if(f.f(u)==chart.unpack(p.l)) expected.push_back(u);
        }
    }
    std::sort(expected.begin(),expected.end());
    if(expected!=answers) throw std::logic_error("sorted seed lists differ");
    std::cout<<split.shared<<','<<records<<','<<checks<<','<<answers.size()<<'\n';
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
