// Reuse the established mixer, affine split and exact cyclic grid.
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

struct Piece { int pos, width; long long digit; };

struct SparseSide {
    const Mixer& f;
    int cap, start, width, high;
    U den, holes, erased, high_mask, external;
    int upper_width=0, block_width=0;
    long long low_digit=0, upper_digit=0;
    Wide lower_coef = 0;
    std::vector<Piece> pieces;
    std::vector<std::pair<int, Wide>> boundaries;

    explicit SparseSide(const Mixer& f, int cap): f(f), cap(cap) {
        int count;
        std::cin >> start >> width >> den >> high >> count;
        if (count<0) {
            std::cin>>upper_width>>block_width>>low_digit>>upper_digit;
            holes=band(cap,f.w.n-cap)|band(start,width)|band(high,upper_width);
            external=holes^f.w.m;
            high_mask=mask(cap)^mask(high);
            U pre=band(cap,f.w.n-cap)|band(start,block_width)|band(high,std::min(block_width,cap-high));
            erased=closure(pre,f.w.b)&mask(high);
            return;
        }
        holes = band(cap, f.w.n-cap) | band(start, width);
        external = f.w.m ^ holes;
        high_mask = mask(cap) ^ mask(high);
        U pre = band(cap, f.w.n-cap);
        for (int i=0; i<count; ++i) {
            Piece p;
            std::cin >> p.pos >> p.width >> p.digit;
            pieces.push_back(p);
            pre |= band(p.pos, p.width);
            if (p.pos < high) lower_coef += Wide(p.digit)*(Wide(1)<<p.pos);
        }
        erased = closure(pre,f.w.b) & mask(high);
        std::set<int> ends;
        for (auto run: runs(pre & mask(cap)))
            if (run.lo+run.size<cap) ends.insert(run.lo+run.size);
        if (lower_coef) ends.insert(high);
        for (int end: ends) {
            Wide slope=0;
            for (auto p: pieces)
                if (p.pos<end) slope += Wide(p.digit)*(Wide(1)<<p.pos);
            boundaries.emplace_back(end,slope);
        }
    }

    U anchor(U base,U z) const {
        U sample=base;
        for (auto p: pieces) sample += (U(p.digit)*z)<<p.pos;
        U y=f.w.unshift(sample&mask(cap),f.w.b);
        return (y&mask(high)&~erased) | ((base+U(lower_coef)*z)&high_mask);
    }

    Words phases(U x) const {
        Words out;
        if (upper_width) {
            for(U i=0;i<std::min(den,mask(width)+1);++i)
                for(U j=0;j<std::min(den,mask(upper_width)+1);++j){
                    U base=((x&external)+(i<<start)+(j<<high))*f.i2&mask(cap),p0=(base>>start)&mask(f.w.b),p1=base>>high;
                    Wide cell=Wide(1)<<block_width;
                    Wide low=Wide(low_digit)*((mask(width)-i)/den), up=Wide(upper_digit)*((mask(width)-i)/den);
                    Wide carry=floordiv(p0+low,Wide(1)<<f.w.b), second=Wide(low_digit)*((mask(upper_width)-j)/den);
                    Wide c0=floordiv((p0&mask(block_width))+std::min(Wide(0),low),cell);
                    Wide c1=floordiv((p0&mask(block_width))+std::max(Wide(0),low),cell);
                    Wide c2=floordiv((p1&mask(block_width))+std::min(Wide(0),up)+std::min(Wide(0),carry)+std::min(Wide(0),second),cell);
                    Wide c3=floordiv((p1&mask(block_width))+std::max(Wide(0),up)+std::max(Wide(0),carry)+std::max(Wide(0),second),cell);
                    if(block_width>=f.w.b)c0=c1=0;
                    if(block_width>=cap-high)c2=c3=0;
                    for(Wide a=c0;a<=c1;++a)for(Wide b=c2;b<=c3;++b) {
                        U w=(base&mask(start)) | (((((p0>>block_width)+U(a))<<block_width)&mask(f.w.b))<<start)
                            | (((((p1>>block_width)+U(b))<<block_width)&mask(cap-high))<<high);
                        out.push_back((f.w.unshift(w,f.w.b)&mask(high)&~erased)|(base&high_mask));
                    }
                }
            unique(out);
            return out;
        }
        for (U residue=0; residue<std::min(den,mask(width)+1); ++residue) {
            U base=f.i2*((x&external)+(residue<<start));
            U last=(mask(width)-residue)/den;
            Words starts{0};
            for (auto [end,slope]: boundaries) {
                if (!slope) continue;
                Wide unit=Wide(1)<<end, initial=base&mask(end);
                Wide stop=floordiv(initial+slope*last,unit);
                if (slope>0)
                    for (Wide c=1;c<=stop;++c) starts.push_back(U((c*unit-initial+slope-1)/slope));
                else
                    for (Wide c=0;c>stop;--c) starts.push_back(U((initial-c*unit)/(-slope)+1));
            }
            unique(starts);
            for (U z: starts) {
                if (z>last) throw std::logic_error("carry partition endpoint");
                out.push_back(anchor(base,z));
            }
        }
        unique(out);
        return out;
    }

    void check(U x) const {
        if(upper_width) {
            U i=((x>>start)&mask(width))%den,j=((x>>high)&mask(upper_width))%den;
            U base=((x&external)+(i<<start)+(j<<high))*f.i2,actual=(f.middle(x)&mask(high)&~erased)|(base&high_mask);
            U u=((x>>start)&mask(width))/den,v=((x>>high)&mask(upper_width))/den;
            Wide low=((base>>start)&mask(f.w.b))+Wide(low_digit)*u;
            Wide carry=floordiv(low,Wide(1)<<f.w.b);
            U upper=(base>>high)+U(Wide(upper_digit)*u+Wide(low_digit)*v+carry);
            if((((f.i2*x>>high)-upper)&mask(cap-high))!=0)throw std::logic_error("divided upper identity");
            auto values=phases(x);
            if(!std::binary_search(values.begin(),values.end(),actual))throw std::logic_error("missing joint anchor");
            return;
        }
        U digit=(x>>start)&mask(width), z=digit/den;
        U base=f.i2*((x&external)+((digit%den)<<start));
        U a=anchor(base,z), middle=f.middle(x)&mask(cap), retained=0;
        for (auto p: pieces) if (p.pos>=high) retained+=(U(p.digit)*z)<<p.pos;
        if ((middle&mask(high)&~erased)!=(a&mask(high)) ||
            ((a+retained)^middle)&high_mask) throw std::logic_error("retained-copy identity");
        auto labels=phases(x);
        if (!std::binary_search(labels.begin(),labels.end(),a)) throw std::logic_error("missing true anchor");
    }
};

int main() try {
    int n,cap,span,cover;
    U K1,K2,G,salt;
    std::string family,mode;
    std::cin>>n>>cap>>span>>K1>>K2>>G>>salt>>family>>mode>>cover;
    Mixer f{Model(n),K1,K2,G,inv(K1),inv(K2)};
    SparseSide l(f,cap),r(f,cap);
    int k=std::min(std::popcount(l.holes),std::popcount(r.holes));
    auto pack=[&](U x,const SparseSide& s) {
        return gather(x,s.external)|(gather(x,s.holes)<<(n-std::popcount(s.holes)));
    };
    auto unpack=[&](U x,const SparseSide& s) {
        return subset(x,s.external)|subset(x>>(n-std::popcount(s.holes)),s.holes);
    };
    if(cover<0||cover>f.w.a||cover+f.w.a>n
       || ((l.erased|r.erased)&mask(cover)))throw std::runtime_error("invisible stride-cover bits");
    std::array<U,64> allowed{};
    const U stride=G&mask(f.w.a), upper=G>>f.w.a, alphabet=1ull<<cover;
    bool sparse_cover=cover>6;
    if(sparse_cover && ((G|(G>>f.w.a))&mask(cover)))
        throw std::runtime_error("long prefix cover requires two zero stride windows");
    if(!sparse_cover)for(U x=0;x<alphabet;++x) for(U y=0;y<alphabet;++y) {
        U first=(x+stride)>>f.w.a;
        U last=(x+(mask(f.w.a)^mask(cover))+stride)>>f.w.a;
        for(U carry=first;carry<=last;++carry) {
            U right=((x+stride)^(y+upper+carry))&mask(cover);
            allowed[right]|=1ull<<(x^y);
        }
    }
    WordGrid grid(cap);
    int axes; std::cin>>axes;
    for(int i=0;i<axes;++i){U q,w;std::cin>>q>>w;grid.add(q,w);}
    Observation obs(n,family,0,0,salt);
    const bool audit=mode=="plant" || mode=="uniform";
    U seed=randword(salt)&f.w.m;
    U target=mode=="plant"?obs(f.f(seed),f.f(seed+G)):audit?randword(salt)&f.w.m:std::stoull(mode,nullptr,0);
    Affine fiber;
    for(int i=0;i<n;++i) {
        fiber.insert(obs.cols[0][i],{0,1ull<<i});
        fiber.insert(obs.cols[1][i],{1ull<<i,0});
    }
    if(int(fiber.null.size())!=n)throw std::runtime_error("observation row rank");
    auto packed=[&](Pair p){return Pair{pack(p.h,r),pack(p.l,l)};};
    Basis basis{};
    for(int i=0;i<n;++i)basis[i]=packed(fiber.null[i]);
    Split chart(n,k,basis);
    if(span<chart.inner||span>n||span-chart.inner>=64||(!audit&&span<n)||(audit&&span==64))
        throw std::runtime_error("affine section width");
    Pair root=packed(fiber.solve(target));
    if(span<n&&mode=="plant")
        root=packed({f.f(seed+G),f.f(seed)})^at(chart.axes,randword(salt)&mask(span));
    if(audit) {
        for(U i=0;i<(n<=13?1ull<<n:256);++i){
            U x=n<=13?i:randword(salt)&f.w.m;
            l.check(x);r.check(x);
        }
    }
    size_t length=1ull<<(k-chart.shared),common=1ull<<chart.shared;
    std::vector<Pair> left(length),right(length),shared(common);
    for(size_t i=0;i<length;++i) {left[i]=at(chart.axes,i<<chart.shared);right[i]=at(chart.axes,i<<k);}
    for(size_t i=0;i<common;++i)shared[i]=at(chart.axes,i);
    std::array<std::unordered_map<U,Words>,2> cache;
    auto phases=[&](int branch,U x)->const Words& {
        auto& s=branch?r:l;
        auto& memo=cache[branch];
        x=unpack(x,s)&s.external;
        if(memo.size()>=65536)memo.clear();
        auto [it,fresh]=memo.try_emplace(x);
        if(fresh){
            it->second=s.phases(x);
            for(auto& v:it->second)v=(v*f.i1-(branch?G:0))&mask(cap);
        }
        return it->second;
    };
    U records=0,checks=0;
    Words answers;
    for(U block=0;block<(1ull<<(span-chart.inner));++block) {
        Pair base=root^at(chart.axes,block<<chart.inner);
        std::vector<Words> lp(length);
        size_t posts=0;
        for(size_t i=0;i<length;++i){lp[i]=phases(0,base.l^left[i].l);posts+=lp[i].size();}
        records+=posts;
        using Entry=std::pair<size_t,U>;
        struct Bucket { U present=0; std::map<U,std::vector<Entry>> lists; };
        std::map<WordGrid::Key,Bucket> table;
        const bool scan=posts<=48;
        if(!scan)
            for(size_t i=0;i<length;++i)for(U p:lp[i]){
                auto& bucket=table[grid.key(p)];
                U low=p&mask(cover);
                if(!sparse_cover)bucket.present|=1ull<<low;
                bucket.lists[low].emplace_back(i,p);
            }
        std::vector<size_t> seen(length,length);
        for(size_t j=0;j<length;++j) {
            auto& rp=phases(1,base.h^right[j].h);
            records+=rp.size();
            auto check=[&](size_t i){
                if(seen[i]==j)return;
                seen[i]=j;
                for(Pair v:shared){
                    Pair q=base^left[i]^right[j]^v;
                    U u=f.undo(unpack(q.l,l)); ++checks;
                    if(f.f(u+G)==unpack(q.h,r))answers.push_back(u);
                }
            };
            if(grid.axes.empty()&&!cover){for(size_t i=0;i<length;++i)check(i);continue;}
            for(U p:rp){
                U raw=(p+G)&mask(cover);
                U compatible=sparse_cover?0:allowed[raw];
                auto matches=[&](U v){
                    U lhs=v&mask(cover),x=lhs^raw;
                    return sparse_cover ? (x&(x+1))==0 : ((compatible>>lhs)&1)!=0;
                };
                if(scan) {
                    for(size_t i=0;i<length;++i)if(seen[i]!=j)
                        for(U v:lp[i])if(matches(v) && grid.passes(p-v)){check(i);break;}
                } else grid.neighbors(grid.key(p),[&](const auto& key){
                    auto it=table.find(key);
                    if(it==table.end())return;
                    auto report=[&](U target){
                        auto found=it->second.lists.find(target);
                        if(found!=it->second.lists.end())for(auto [i,v]:found->second)
                            if(seen[i]!=j && grid.passes(p-v))check(i);
                    };
                    if(sparse_cover)for(int t=0;t<=cover;++t)report(raw^mask(t));
                    else for(U bits=it->second.present&compatible;bits;bits&=bits-1)
                        report(std::countr_zero(bits));
                });
            }
        }
    }
    std::sort(answers.begin(),answers.end());
    if(!audit){for(U u:answers)std::cout<<u<<'\n';return 0;}
    Words expected;
    for(U i=0;i<(1ull<<span);++i) {
        if(span==n){if(obs(f.f(i),f.f(i+G))==target)expected.push_back(i);}
        else {Pair q=root^at(chart.axes,i);U u=(f.undo(unpack(q.h,r))-G)&f.w.m;
              if(f.f(u)==unpack(q.l,l))expected.push_back(u);}
    }
    std::sort(expected.begin(),expected.end());
    if(expected!=answers)throw std::logic_error("sorted seed lists differ");
    std::cout<<span<<','<<chart.shared<<','<<records<<','<<checks<<','<<answers.size()<<'\n';
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
