// Exact circular range queries on the sums of unordered per-bit generator pairs.
#include "../xsetseed_astra_w2_invgraph/common.hpp"
#include <iostream>
#include <string>

struct Labels {
    U zero, ones;
    int colors;
};

struct Profiles {
    Model model;
    int k, cut, lead, s1, s2, types;
    U first, second, radius;
    std::vector<std::array<U,4>> weights;
    std::vector<std::vector<U>> sums;
    std::vector<int> lookup;
    U entries=0, oracle_pairs=0;

    Profiles(int n,int k,U k1,U k2) : model(n),k(k),cut(n-k),
        lead(std::max(0,2*model.b-cut)),s1(cut-model.b),s2(std::max(0,cut-2*model.b)),
        types(1<<(2*k-lead)),first(inv(k1)),second(inv(k2)),radius(2*mask(n-model.a)) {
        int profiles=1;
        for(int i=0;i<k;++i) {
            profiles *= i<lead?3:10;
            std::array<U,4> w{};
            for(int color=0;color<4;++color) {
                U v=(1ull<<(cut+i)) + ((color&1)?-1ull:1ull)*(1ull<<(s1+i));
                if(i>=lead) v+=((color&2)?-1ull:1ull)*(1ull<<(s2+i-lead));
                w[color]=first*v&model.m;
            }
            weights.push_back(w);
        }
        sums.resize(profiles);
        lookup.resize(types*types);
        for(int a=0;a<types;++a) for(int b=0;b<types;++b) {
            int id=0,scale=1;
            for(int i=0;i<k;++i) {
                int x=color(a,i),y=color(b,i);
                if(x>y) std::swap(x,y);
                id+=scale*(y*(y+1)/2+x);
                scale*=i<lead?3:10;
            }
            lookup[a*types+b]=id;
        }
    }
    int color(int t,int i) const {
        return ((t>>i)&1) | (i<lead?0:(((t>>(k+i-lead))&1)<<1));
    }
    U completed(U word,U top) const {
        U raw=((word*second)&mask(cut))+(top<<cut);
        return first*model.unshift(raw,model.b)&model.m;
    }
    Labels label(U x) const {
        U raw=model.unshift((x*second)&mask(cut),model.b);
        int c=((raw>>s1)&mask(k)) | (((raw>>s2)&mask(k-lead))<<k);
        return {completed(x,0),completed(x,mask(k)),c};
    }
    bool passes(Labels high,Labels low,U stride) {
        auto& values=sums[lookup[high.colors*types+low.colors]];
        if(values.empty()) {
            values.push_back(0);
            for(int i=0;i<k;++i) {
                U x=weights[i][color(high.colors,i)],y=weights[i][color(low.colors,i)];
                std::vector<U> expanded;
                for(U v:values) {
                    expanded.push_back(v);
                    expanded.push_back((v+x)&model.m);
                    if(x!=y) expanded.push_back((v+y)&model.m);
                    expanded.push_back((v+x+y)&model.m);
                }
                std::sort(expanded.begin(),expanded.end());
                expanded.erase(std::unique(expanded.begin(),expanded.end()),expanded.end());
                values.swap(expanded);
            }
            entries+=values.size();
        }
        U center=stride+low.ones-high.zero;
        U a=(center-radius)&model.m,b=(center+radius)&model.m;
        auto it=std::lower_bound(values.begin(),values.end(),a);
        if(a>b) return it!=values.end() || values.front()<=b;
        return it!=values.end() && *it<=b;
    }
    bool literal(U h,U l,U stride) const {
        for(U i=0;i<=mask(k);++i) for(U j=0;j<=mask(k);++j) {
            U v=(completed(h,i)-completed(l,j)-stride)&model.m;
            if(std::min(v,(-v)&model.m)<=radius) return true;
        }
        return false;
    }
};

U reverse_bits(U x,int n) {
    U y=0;
    for(int j=0;j<n;++j) y=(y<<1)|((x>>j)&1);
    return y;
}

int main(int argc,char** argv) {
    int first=argc>1?std::stoi(argv[1]):12,last=argc>2?std::stoi(argv[2]):24;
    if(first<12 || last>24 || first>last) throw std::runtime_error("expected widths 12 through 24");
    for(int n=first;n<=last;++n) {
        Model model(n);
        int k=(n+3)/6;
        U rng=928472+n,k1=(randword(rng)|1)&model.m,k2=(randword(rng)|1)&model.m;
        U stride=randword(rng)&model.m;
        Profiles index(n,k,k1,k2);
        auto mixer=[&](U u) {
            u&=model.m;
            U y=(u^(u>>model.a))*k1&model.m;
            return (y^(y>>model.b))*k2&model.m;
        };
        auto undo=[&](U x) {
            U y=model.unshift(inv(k2)*x&model.m,model.b);
            return model.unshift(inv(k1)*y&model.m,model.a);
        };
        U mh=model.m,ml=model.m;
        if(n%2) { mh^=2; ml^=4; }
        std::vector<U> reverse(1<<((n+1)/2));
        for(U i=0;i<reverse.size();++i) reverse[i]=reverse_bits(i,(n+1)/2);
        auto observation=[&](U high,U low) {
            int half=(n+1)/2;
            U rev=((reverse[low&mask(half)]<<half)|reverse[low>>half])>>(2*half-n);
            return (mh&high) ^ (ml&rev);
        };
        U target=randword(rng)&model.m;
        if(n%3==0) {
            U plant=randword(rng)&model.m;
            target=observation(mixer(plant+stride),mixer(plant));
        }
        Basis generators{};
        for(int i=0;i<n;++i) generators[i]={
            (ml>>i&1)<<i,(mh>>i&1)<<(n-1-i)};
        Split chart(n,k,generators);
        Pair root{target&mh,reverse_bits(target&~mh,n)};
        int count=1<<(k-chart.shared);
        std::vector<Pair> ls(count),rs(count);
        std::vector<Labels> left(count);
        for(int i=0;i<count;++i) {
            ls[i]=at(chart.axes,U(i)<<chart.shared);
            rs[i]=at(chart.axes,U(i)<<k);
        }
        U passing=0,probes=0;
        std::vector<U> solutions,reference;
        for(U j=0;j<(1ull<<(n-chart.inner));++j) {
            Pair base=root^at(chart.axes,j<<chart.inner);
            for(int i=0;i<count;++i) left[i]=index.label(base.l^ls[i].l);
            for(auto r:rs) {
                U high=base.h^r.h;
                auto h=index.label(high);
                for(int i=0;i<count;++i) {
                    bool pass=index.passes(h,left[i],stride);
                    if((probes++ % 997)==0 && index.oracle_pairs<500) {
                        if(pass!=index.literal(high,base.l^ls[i].l,stride)) throw std::runtime_error("witness mismatch");
                        ++index.oracle_pairs;
                    }
                    if(pass) for(int s=0;s<(1<<chart.shared);++s) {
                        ++passing;
                        Pair point=base^r^ls[i]^at(chart.axes,s);
                        U u=undo(point.l);
                        if(mixer(u+stride)==point.h) solutions.push_back(u);
                    }
                }
            }
        }
        for(U u=0;u<=model.m;++u)
            if(observation(mixer(u+stride),mixer(u))==target) reference.push_back(u);
        std::sort(solutions.begin(),solutions.end());
        if(reference!=solutions) throw std::runtime_error("forward mismatch");
        std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"clipped\":"<<index.lead
                 <<",\"K1\":"<<k1<<",\"K2\":"<<k2<<",\"G\":"<<stride
                 <<",\"entries\":"<<index.entries<<",\"pair_oracles\":"<<index.oracle_pairs
                 <<",\"pairs\":"<<probes<<",\"verified_points\":"<<passing
                 <<",\"solutions\":"<<solutions.size()<<"}\n";
    }
}
