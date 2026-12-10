#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

using U = uint64_t;
U mask(int bits) { return (U{1} << bits)-1; }
constexpr U G = 0x9e3779b97f4a7c15ULL, K1 = 0xbf58476d1ce4e5b9ULL, K2 = 0x94d049bb133111ebULL;
U inv(U k) {
    U x=k;
    for(int j=0;j<6;j++) x*=2-k*x;
    return x;
}
U reverse_bits(U x, int n) {
    U y=0;
    for(int i=0;i<n;i++) { y=2*y+(x&1); x>>=1; }
    return y;
}
struct Bitmap {
    int left, right;
    std::vector<U> words;
    size_t stride() const { return size_t{1} << std::max(0,right-6); }
    Bitmap(int l,int r):left(l),right(r),words((size_t{1}<<l)*stride()) {}
    void mark(U x,U y) { words[(x&mask(left))*stride()+((y&mask(right))>>6)] |= U{1}<<(y&mask(right)&63); }
    bool has(U x,U y) const { return words[(x&mask(left))*stride()+((y&mask(right))>>6)]>>(y&mask(right)&63)&1; }
    U count() const { U s=0; for(U x:words) s+=std::popcount(x); return s; }
    void fold_left() {
        size_t half=words.size()/2;
        for(size_t i=0;i<half;i++) words[i]|=words[i+half];
        words.resize(half); left--;
    }
    void fold_right() {
        size_t step=stride();
        if(step==1) {
            int shift=1<<(right-1);
            for(U &x:words) x=(x|(x>>shift))&mask(shift);
        } else {
            for(size_t i=0;i<words.size()/2;i++) {
                size_t from=2*(i/(step/2))*(step/2)+i%(step/2);
                words[i]=words[from]|words[from+step/2];
            }
            words.resize(words.size()/2);
        }
        right--;
    }
};
int main(int argc,char**argv) {
    int n=argc==2?std::atoi(argv[1]):12;
    if(n<12||n>24) return 2;
    int a=(30*n+32)/64,b=(27*n+32)/64, k=std::max(1,a/4), h=n-b, q=(n-a)/2,p=n-q;
    U N=U{1}<<n, m=N>>k, W=2*mask(n-a), target=0x67b28fc3&mask(n);
    auto forward=[&](U u) { U y=(u^(u>>a))*K1&mask(n); return (y^(y>>b))*K2&mask(n); };
    Bitmap all(h,h);
    std::vector<std::pair<int,int>> cuts{{0,0},{p-b,std::max(0,q-b)},{n/4,n/4},{n/3,n/3}};
    std::vector<Bitmap> chosen;
    for(auto [l,r]:cuts) chosen.emplace_back(l,r);
    std::vector<U> truth, hits;
    // Reversal lookup per byte keeps the full 24-bit check inexpensive.
    std::array<U,256> rev;
    for(int i=0;i<256;i++) rev[i]=reverse_bits(i,8);
    auto reverse=[&](U x) {return ((rev[x&255]<<16)|(rev[(x>>8)&255]<<8)|rev[(x>>16)&255])>>(24-n);};
    for(U u=0;u<N;u++){
        U l=forward(u), r=forward((u+G)&mask(n));
        all.mark(l,r);
        for(auto& table:chosen) table.mark(l,r);
        if((reverse(l)^r)==target) truth.push_back(u);
    }
    // Exact membership in the relaxed canonical digit box, via interval union.
    std::vector<int> diff(m+1);
    auto interval=[&](U l,U r){++diff[l];--diff[r+1];};
    int s1=std::max(0,n-k-b), s2=std::max(0,n-k-2*b);
    int d1=2*int(mask(n-b-s1)),d2=2*int(mask(n-2*b-s2));
    U I=inv(K1), J=inv(K2);
    for(int i=-d1;i<=d1;i++)for(int j=-d2;j<=d2;j++){
        U center=I*((U(i)<<s1)+(U(j)<<s2));
        U l=(center-W)&(m-1),r=(center+W)&(m-1);
        if(2*W+1>=m) interval(0,m-1);
        else if(l<=r) interval(l,r);
        else {interval(l,m-1); interval(0,r);}
    }
    for(U i=1;i<m;i++)diff[i]+=diff[i-1];
    auto anchor=[&](U x){U w=(x*J)&(m-1);return w^(w>>b)^(w>>(2*b));};
    std::vector<U> graph(chosen.size()), leaf(chosen.size());
    std::vector<uint8_t> passes(N);
    for(U x=0;x<N;x++){
        U y=reverse(x)^target;
        bool pass=diff[(I*(anchor(y)-anchor(x))-G)&(m-1)]>0;
        passes[x]=pass;
        for(size_t i=0;i<chosen.size();i++) if(chosen[i].has(x,y)) { graph[i]++; leaf[i]+=pass; }
        if(!pass) continue;
        U w=x*J&mask(n),v=(w^(w>>b)^(w>>(2*b)))*I&mask(n);
        U u=v^(v>>a)^(v>>(2*a));
        if(forward((u+G)&mask(n))==y) {
            for(auto& table:chosen) assert(table.has(x,y));
            hits.push_back(u);
        }
    }
    std::sort(hits.begin(),hits.end());
    assert(hits==truth);
    for(int l=h;l>=0;l--) {
        auto table=all;
        for(int r=h;r>=0;r--) {
            U B=table.count();
            assert(r || B==(U{1}<<l));
            assert(l || B==(U{1}<<r));
            std::cout<<n<<','<<l<<','<<r<<','<<B;
            auto it=std::find(cuts.begin(),cuts.end(),std::pair{l,r});
            U population=N, surviving=leaf[0];
            if(B!=(U{1}<<(l+r))) {
                population=surviving=0;
                const U ls=mask(l), rs=mask(r);
                const auto stride=table.stride();
                for(U x=0;x<N;x++) {
                    U right=(reverse(x)^target)&rs;
                    U hit=(table.words[(x&ls)*stride+(right>>6)]>>(right&63))&1;
                    population+=hit;
                    surviving+=hit&passes[x];
                }
            }
            if(l+r<=n) assert(population==(B<<(n-l-r)));
            for(U u:truth) assert(table.has(forward(u),forward((u+G)&mask(n))));
            if(it!=cuts.end()){
                size_t i=it-cuts.begin();
                assert(B==chosen[i].count() && graph[i]==population && leaf[i]==surviving);
            }
            std::cout<<','<<population<<','<<surviving<<','<<hits.size();
            std::cout<<'\n';
            if(r) table.fold_right();
        }
        if(l) all.fold_left();
    }
}
