// Mixed bottom rows with independent joint columns throughout the word.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

using U = std::uint64_t;
U mask(int bits) { return bits == 64 ? ~U{} : (U{1} << bits) - 1; }
void require(bool ok) { if (!ok) throw std::logic_error("failed exact check"); }

struct Mixer {
    int n, a, b;
    U m, k1, k2, stride;
    U mid(U u) const { u &= m; return k1 * (u ^ (u >> a)) & m; }
    U operator()(U u) const { U y = mid(u); return k2 * (y ^ (y >> b)) & m; }
};
struct Observation {
    int n, r, w;
    U low, rest;
    std::vector<U> cols;
    std::array<std::array<U,256>,8> bytes{};
    std::vector<U> low_inverse;
    bool dense;
    explicit Observation(int width, int rows, bool random_blocks=false) : n(width), r(rows), w((n-r)/2),
        low(mask(r)), rest(mask(n-r)), dense(random_blocks) {
        if (dense) {
            std::mt19937_64 rng(230199+n);
            auto basis=[&](int size) {
                std::vector<U> v(size);
                for(int i=0;i<size;++i) v[i]=U{1}<<i;
                for(int t=0;t<10*size;++t) {
                    int i=rng()%size,j=rng()%size;
                    if(i!=j) v[i]^=v[j];
                }
                return v;
            };
            for(auto x:basis(r)) cols.push_back(x^((rng()&rest)<<r));
            for(auto x:basis(n-r)) cols.push_back(x<<r);
        } else {
            for(int j=0;j<n;++j) cols.push_back(fixed(U{1}<<j));
        }
        for(int i=0;i<n;++i) for(int j=0;j<256;++j)
            if((j>>(i%8))&1) bytes[i/8][j]^=cols[i];
        low_inverse.resize(low+1);
        for(U z=0;z<=low;++z) low_inverse[(*this)(z)&low]=z;
    }
    U fixed(U y) const {
        U tail = y >> r;
        U rotated = ((tail << w) & rest) | (tail >> (n-r-w));
        return (y & low) ^ ((y & low) << w) ^ (rotated << r);
    }
    U operator()(U y) const {
        if(!dense) return fixed(y);
        U value=0;
        for(int i=0;y;++i,y>>=8) value^=bytes[i][y&255];
        return value;
    }
    int rank(int start, int length) const {
        std::array<U,64> piv{};
        int result=0;
        auto insert = [&](U x) {
            while (x) {
                int j=std::bit_width(x)-1;
                if (!piv[j]) { piv[j]=x; ++result; return; }
                x ^= piv[j];
            }
        };
        for (int j=start; j<start+length; ++j) { insert(U{1} << j); insert(cols[j]); }
        return result;
    }
};
struct Band { int start, size; bool left; };
struct Record { U u, y, z; };
using Records = std::vector<Record>;
struct Key {
    U lo, hi;
    auto operator<=>(const Key&) const = default;
};
template<class Fn> void subsets(U bits, Fn visit) {
    U x=0;
    do { visit(x); x=(x-bits)&bits; } while (x);
}
std::map<U,Records> pieces(const Mixer& f, const std::vector<Band>& bands, bool side, U fixed, U free) {
    U own=0, incoming=0;
    for (unsigned j=0; j<bands.size(); ++j) if (bands[j].left==side) {
        own |= mask(bands[j].size) << bands[j].start;
        if (j) incoming |= U{1} << (j-1);
    }
    std::map<U,Records> out;
    subsets(incoming,[&](U guesses) {
        subsets(free & own,[&](U variable) {
            U u=(fixed & own) | variable, added=0, trace=guesses;
            for (unsigned j=0; j<bands.size(); ++j) if (bands[j].left==side) {
                auto [p,w,left]=bands[j];
                U m=mask(w), c=j ? ((guesses>>(j-1)) & 1) : 0;
                U sum=((u>>p)&m) + ((f.stride>>p)&m) + c;
                added |= (sum&m)<<p;
                if (j+1<bands.size()) trace |= (sum>>w)<<j;
            }
            out[trace].push_back({u,f.mid(u),f.mid(added)});
        });
    });
    return out;
}
U inverse_odd(U q) {
    U inv=1;
    for (int k=1;k<64;k*=2) inv *= 2-q*inv;
    return inv;
}
std::set<U> solve(const Mixer& f,const Observation& obs,U target,U fixed,U free,U& probes,U& hits) {
    int p=obs.r;
    std::vector<Band> bands;
    for (int i=0;i<f.n;++i) {
        bool side=i%f.a<p;
        if (bands.empty() || bands.back().left!=side) bands.push_back({i,0,side});
        ++bands.back().size;
    }
    auto aa=pieces(f,bands,true,fixed,free), bb=pieces(f,bands,false,fixed,free);
    U pm=mask(p), bm=mask(f.b), inv=inverse_odd(f.k2);
    std::set<U> answers;
    for (const auto& [tr,as]:aa) {
        auto group=bb.find(tr);
        if (group==bb.end()) continue;
        std::map<Key,Records> buckets;
        for (const auto& e:group->second) {
            require(((e.y|e.z)&pm)==0);
            buckets[{(e.y>>f.b)&pm,(e.z>>f.b)&pm}].push_back(e);
        }
        for (auto a:as) for (U xl=0;xl<=pm;++xl) {
            U xh=obs.low_inverse[xl^(target&pm)], wl=(inv*xl)&pm, wh=(inv*xh)&pm;
            for (U cl:{0,1}) for (U ch:{0,1}) {
                Key key{((wl^(a.y&pm))-(a.y>>f.b)-cl)&pm,
                        ((wh^(a.z&pm))-(a.z>>f.b)-ch)&pm};
                ++probes;
                auto it=buckets.find(key);
                if (it==buckets.end()) continue;
                for (auto b:it->second) {
                    ++hits;
                    if ((((a.y&bm)+(b.y&bm))>>f.b)!=cl ||
                        (((a.z&bm)+(b.z&bm))>>f.b)!=ch) continue;
                    U u=a.u|b.u;
                    if ((f(u)^obs(f(u+f.stride)))==target) require(answers.insert(u).second);
                }
            }
        }
    }
    return answers;
}
void run(int n,int mode) {
    int r=std::max(1,((mode==2?15:10)*n+32)/64);
    Observation obs(n,r,mode==3);
    std::mt19937_64 rng(270017+3*n+mode);
    Mixer f{n,(30*n+32)/64,(27*n+32)/64,mask(n),rng()|1,rng()|1,rng()};
    if (mode==2) f.stride = n%2 ? 0 : (U{1}<<(n-1));
    U seed=rng()&f.m, free=f.m;
    if (n==64) {
        free=0;
        while (std::popcount(free)<14) free |= U{1}<<(rng()%n);
    }
    U fixed=seed&~free, target=mode==1 ? rng()&f.m : f(seed)^obs(f(seed+f.stride));
    int width=mode==3 ? std::max(1,obs.w-int(std::bit_width(unsigned(n)))) : obs.w;
    for (int i=0;i+width<=n;++i) require(obs.rank(i,width)==2*width);
    require(obs.rank(n-obs.w-1,obs.w+1)<2*(obs.w+1));
    std::set<U> brute;
    subsets(free,[&](U v) { U u=fixed|v; if ((f(u)^obs(f(u+f.stride)))==target) brute.insert(u); });
    U probes=0,hits=0;
    require(solve(f,obs,target,fixed,free,probes,hits)==brute);
    std::cout<<n<<','<<mode<<','<<r<<','<<width<<','<<(U{1}<<std::popcount(free))<<','
             <<probes<<','<<hits<<','<<brute.size()<<'\n';
}
int main(int argc,char** argv) {
    int lo=argc>1?std::stoi(argv[1]):12,hi=argc>2?std::stoi(argv[2]):24;
    std::cout<<"n,mode,r,all_window_width,seeds,probes,intersections,answers\n";
    for (int n=lo;n<=hi;++n) for (int mode=0;mode<4;++mode) run(n,mode);
}
