// The dense-residue specialization of the crossed interior join.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using U = uint64_t;
using Pair = std::pair<U,U>;
using Words = std::vector<U>;
U mask(int n) { return n == 64 ? ~U(0) : (U(1)<<n)-1; }
U reverse_bits(U z,int r) {
    U y=0;
    for (int j=0;j<r;++j) y=(y<<1)|((z>>j)&1);
    return y;
}
struct Mixer {
    int n,a,b;
    U m,K,D,G;
    U first(U z) const { z&=m; return K*(z^(z>>a))&m; }
    U operator()(U z) const { U y=first(z); return D*(y^(y>>b))&m; }
};
struct Matrix {
    std::vector<int> dst;
    std::array<std::array<U,256>,8> byte{};
    Matrix(int n,int s,int r) : dst(n) {
        std::vector<int> left;
        for (int j=0;j<n;++j) if (j<s || j>=s+r) left.push_back(j);
        for (int j=0;j<n;++j) dst[j]=j<r?s+r-1-j:left[n-1-j];
        for (int j=0;j<n;++j) for (int x=0;x<256;++x)
            if ((x>>(j%8))&1) byte[j/8][x]|=U(1)<<dst[j];
    }
    U operator()(U x) const {
        U v=0;
        for (size_t j=0;8*j<dst.size();++j) v|=byte[j][(x>>(8*j))&255];
        return v;
    }
};
struct Band {int pos,width; bool A;};
struct Entry {U raw,L,H;};
using Lists=std::unordered_map<U,std::vector<Entry>>;
Lists parts(const Mixer& f,const std::vector<Band>& bands,bool A,U fixed,U free) {
    U own=0; std::vector<int> incoming;
    for (size_t j=0;j<bands.size();++j) if (bands[j].A==A) {
        own|=mask(bands[j].width)<<bands[j].pos;
        if (j) incoming.push_back(int(j)-1);
    }
    U move=free&own; Lists out;
    for (U q=0;q<(U(1)<<incoming.size());++q) {
        U tr0=0;
        for (size_t j=0;j<incoming.size();++j) tr0|=((q>>j)&1)<<incoming[j];
        U sub=0;
        do {
            U u=(fixed&own)|sub, add=0,tr=tr0;
            for (size_t j=0;j<bands.size();++j) if (bands[j].A==A) {
                auto [pos,width,side]=bands[j];
                U m=mask(width),c=j?((tr0>>(j-1))&1):0;
                U sum=((u>>pos)&m)+((f.G>>pos)&m)+c;
                add|=(sum&m)<<pos;
                if (j+1<bands.size()) tr|=(sum>>width)<<j;
            }
            out[tr].push_back({u,f.first(u),f.first(add)});
            sub=(sub-move)&move;
        } while (sub);
    }
    return out;
}
struct Key {
    U bl,ah,up_l,up_h,syn;
    bool operator==(const Key&) const = default;
};
struct Hash {
    size_t operator()(const Key& k) const {
        U h=k.bl;
        for (auto v:{k.ah,k.up_l,k.up_h,k.syn}) h=(h^v)*0x9e3779b185ebca87ULL+(h>>27);
        return h^(h>>32);
    }
};
struct Stats {U A=0,B=0,visits=0;};
std::set<U> crossed(const Mixer& f,const Matrix& pi,U target,int s,int r,U fixed,U free,Stats& st) {
    std::vector<Band> bands;
    for (int j=0;j<f.n;++j) {
        bool own=j%f.a>=s && j%f.a<s+r;
        if (bands.empty() || bands.back().A!=own) bands.push_back({j,0,own});
        ++bands.back().width;
    }
    auto aa=parts(f,bands,true,fixed,free), bb=parts(f,bands,false,fixed,free);
    U lm=mask(s+r),hm=mask(r),bm=mask(f.b),t=(target>>s)&hm;
    std::set<U> ans;
    for (const auto& [tr,A]:aa) {
        if (!bb.contains(tr)) continue;
        auto& B=bb.at(tr);
        std::set<Pair> ats,bts;
        for (auto e:A) ats.emplace(e.H&hm,(e.H>>f.b)&hm);
        for (auto e:B) bts.emplace(e.L&lm,(e.L>>f.b)&lm);
        std::unordered_map<Key,std::vector<Pair>,Hash> index;
        for (auto e:B) for (auto [ah,upper]:ats) for (U carry:{0,1}) {
            U w=((e.H+ah)^((e.H>>f.b)+upper+carry))&hm;
            U syn=reverse_bits((w*f.D)&hm,r)^t;
            index[{e.L&lm,ah,(e.L>>f.b)&lm,upper,syn}].emplace_back(e.raw,carry);
            ++st.B;
        }
        for (auto e:A) for (auto [bl,upper]:bts) for (U carry:{0,1}) {
            U w=((e.L+bl)^((e.L>>f.b)+upper+carry))&lm;
            U syn=((w*f.D)>>s)&hm;
            auto it=index.find({bl,e.H&hm,upper,(e.H>>f.b)&hm,syn});
            ++st.A;
            if (it==index.end()) continue;
            for (auto [other,guess]:it->second) {
                ++st.visits;
                U u=e.raw|other,yL=f.first(u),yH=f.first(u+f.G);
                if ((((e.L&bm)+((yL-e.L)&bm))>>f.b)!=carry ||
                    (((e.H&bm)+((yH-e.H)&bm))>>f.b)!=guess) continue;
                if ((f(u)^pi(f(u+f.G)))==target && !ans.insert(u).second)
                    throw std::logic_error("duplicate");
            }
        }
    }
    return ans;
}
void run(int n,int mode) {
    std::mt19937_64 rng(0xc16a000+n*173+mode);
    int s=(15*n+32)/64,r=std::max(1,(17*n+64)/128);
    Mixer f{n,(30*n+32)/64,(27*n+32)/64,mask(n),rng()|1,rng()|1,rng()&mask(n)};
    if (mode==2) f.G=0;
    U seed=rng()&f.m,free=f.m;
    if (n==64) {
        free=0;
        while (std::popcount(free)<16) free|=U(1)<<(rng()%64);
    }
    Matrix pi(n,s,r);
    U target=mode==1?rng()&f.m:f(seed)^pi(f(seed+f.G));
    U fixed=seed&~free,sub=0;
    std::set<U> reference;
    do {
        U u=fixed|sub;
        if ((f(u)^pi(f(u+f.G)))==target) reference.insert(u);
        sub=(sub-free)&free;
    } while (sub);
    Stats st;
    if (crossed(f,pi,target,s,r,fixed,free,st)!=reference) throw std::logic_error("answer mismatch");
    std::cout<<n<<','<<mode<<','<<s<<','<<r<<','<<(U(1)<<std::popcount(free))<<','
             <<st.A<<','<<st.B<<','<<st.visits<<','<<reference.size()<<std::endl;
}
int main(int argc,char** argv) {
    int lo=argc>1?std::stoi(argv[1]):12,hi=argc>2?std::stoi(argv[2]):24;
    std::cout<<"n,mode,low_left,width,seeds_checked,left_probes,right_postings,visits,answers\n";
    for (int n=lo;n<=hi;++n) {
        run(n,0); run(n,1);
        if (n==12 || n==64) run(n,2);
    }
}
