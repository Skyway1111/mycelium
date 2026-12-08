// Reuse the exact graph reduction, mixer, and lattice geometry of Wave 3A.
#define main previous_lattice_driver
#include "../xsetseed_astra_w3_lll/solver.cpp"
#undef main
#include <map>

std::vector<U> incoming(int a, int digits,U g) {
    U m=mask(digits), lim=U(1)<<a;
    std::vector<U> rows(m+1);
    for (U x=0;x<=m;++x) for (U y=0;y<=m;++y) {
        U lo=x+(g&(lim-1)), hi=lo+lim-1-m;
        for (U carry=lo>>a;carry<=(hi>>a);++carry) {
            U right=((x+g)^(y+(g>>a)+carry))&m;
            rows[right]|=U(1)<<(x^y);
        }
    }
    return rows;
}
struct Group {
    U present=0;
    int count=0;
    std::array<int,64> head{};
};
struct SliceSpan {
    std::array<Pair,128> pivot{};
    static int lead(Pair v) {
        return v.h?127-std::countl_zero(v.h):(v.l?63-std::countl_zero(v.l):-1);
    }
    Pair reduce(Pair v)const {
        for(int i=lead(v);i>=0 && lead(pivot[i])>=0;i=lead(v)) v=v^pivot[i];
        return v;
    }
    void add(Pair v) {
        v=reduce(v);
        if(int i=lead(v);i>=0) pivot[i]=v;
    }
};
int main(int argc,char **argv) try {
    if(argc!=6 && argc!=7) return 2;
    bool bounded=argc==7; U g=bounded?std::stoull(argv[6]):G;
    int n=std::stoi(argv[1]), k=std::stoi(argv[2]), bits=std::stoi(argv[3]);
    U rng=std::stoull(argv[4]);
    std::string family=argv[5];
    Model f(n);
    int t=std::min(6,std::max(0,n-2*f.b-k));
    if(n<12||n>64||k<1||k>15||(bounded&&g>mask(k))||bits<2*k||bits>n||bits>=63) return 2;
    U plant=randword(rng)&f.m;
    Pair origin{f.f(plant+g),f.f(plant)};
    auto rows=sample(n,rng,family,origin);
    Split chart(n,k,eliminate(rows,n).axes);
    auto relation=incoming(f.a,t,g);
    Filter filter(n,k,bounded?"short_phases.txt":"phases.txt");
    U raw_base=(bounded && bits<n)?plant&~mask(21):0;
    int raw_bits=(bounded && bits<n)?21:n;
    auto inside=[&](U u){return (u&~mask(raw_bits))==raw_base;};
    auto grid=[&](Vec v) {
        for(int j=0;j<3;++j) v[j] >>= filter.ax[j].shift;
        return v;
    };
    int N=1<<(k-chart.shared);
    std::vector<Pair> L(N),H(N),common(1<<chart.shared);
    for(int i=0;i<N;++i) {
        L[i]=at(chart.axes,U(i)<<chart.shared);
        H[i]=at(chart.axes,U(i)<<k);
    }
    for(int i=0;i<int(common.size());++i) common[i]=at(chart.axes,i);
    std::vector<int> next(N);
    std::vector<Vec> left_coord(N);
    std::vector<U> hits,reference;
    U blocks=U(1)<<(bits-chart.inner), coarse=0,filtered=0,products=0,leaves=0;
    Pair base=origin;
    for(U block=0;block<blocks;++block) {
        std::map<Vec,Group> groups;
        for(int j=0;j<N;++j) {
            U val=filter.anchor(f,base.l^L[j].l,true), tag=val&mask(t);
            auto coords=filter.tag(val);
            left_coord[j]=coords;
            auto &group=groups[grid(coords)];
            next[j]=group.head[tag];group.head[tag]=j+1;
            group.present|=U(1)<<tag; ++group.count;
        }
        for(int i=0;i<N;++i) {
            U val=filter.anchor(f,base.h^H[i].h,true), allow=relation[val&mask(t)];
            Vec coords=filter.tag(val-(bounded?0:g)), bin=grid(coords);
            std::array<std::vector<U>,3> neighbors;
            for(int axis=0;axis<3;++axis) {
                U count=filter.ax[axis].bins;
                for(U d=0;d<std::min(U(3),count);++d)
                    neighbors[axis].push_back((bin[axis]+d-1)&(count-1));
            }
            for(U x:neighbors[0]) for(U y:neighbors[1]) for(U z:neighbors[2]) {
                auto it=groups.find({x,y,z});
                if(it==groups.end()) continue;
                auto &group=it->second;
                ++products;
                coarse+=group.count;
                U active=allow&group.present;
                while(active) {
                    int tag=std::countr_zero(active);active &= active-1;
                    for(int j=group.head[tag]-1;j>=0;j=next[j]-1) {
                        ++filtered;
                        if(!filter.pass(coords,left_coord[j])) continue;
                        Pair partial=base^H[i]^L[j];
                        for(Pair v:common) {
                            ++leaves; auto point=partial^v;
                            U u=f.u(point.l);
                            if((!bounded||(u&mask(k))<=mask(k)-g) && inside(u) && f.f(u+g)==point.h) hits.push_back(u);
                        }
                    }
                }
            }
        }
        if(block+1<blocks) base=base^chart.axes[chart.inner+std::countr_zero(block+1)];
    }
    U exception_count=0;
    if(bounded) {
        SliceSpan span;
        for(int i=0;i<bits;++i) span.add(chart.axes[i]);
        for(U hi=0;hi<(U(1)<<(raw_bits-k));++hi)
            for(U j=0;j<g;++j) {
                U u=raw_base+(hi<<k)+mask(k)-j;
                ++exception_count;
                Pair point{f.f(u+g),f.f(u)};
                if(SliceSpan::lead(span.reduce(point^origin))<0) hits.push_back(u);
            }
    }
    // Independent exhaustive forward search on whole words, inverse search on slices.
    if(bits==n) {
        U tbl[2][8][256]{},target=0;
        for(int i=0;i<n;++i) {
            target|=U(rows[i].t)<<i;
            for(int j=0;j<n;++j) for(int h=0;h<2;++h)
                tbl[h][j/8][1<<(j%8)]|=(((h?rows[i].h:rows[i].l)>>j)&1)<<i;
        }
        for(auto &side:tbl) for(auto &byte:side) for(int i=1;i<256;++i)
            if(i&(i-1)) byte[i]=byte[i&(i-1)]^byte[i&-i];
        for(U u=0;u<(U(1)<<n);++u) {
            U v=f.f(u),h=f.f(u+g),syndrome=0;
            for(int b=0;b<(n+7)/8;++b) { syndrome^=tbl[0][b][v&255]^tbl[1][b][h&255];v>>=8;h>>=8; }
            if(syndrome==target) reference.push_back(u);
        }
    } else {
        Pair point=origin;
        for(U j=0;j<(U(1)<<bits);++j) {
            U u=(f.u(point.h)-g)&f.m;
            if(inside(u) && f.f(u)==point.l) reference.push_back(u);
            if(j+1<(U(1)<<bits)) point=point^chart.axes[std::countr_zero(j+1)];
        }
    }
    std::sort(hits.begin(),hits.end()); std::sort(reference.begin(),reference.end());
    if(hits!=reference || !std::binary_search(hits.begin(),hits.end(),plant)) return 1;
    std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"t\":"<<t<<",\"bits\":"<<bits
             <<",\"family\":\""<<family<<"\",\"shared\":"<<chart.shared<<",\"coarse\":"<<coarse
             <<",\"word_products\":"<<products<<",\"indexed\":"<<filtered
             <<",\"exceptions\":"<<exception_count<<",\"leaves\":"<<leaves<<",\"solutions\":"<<hits.size()<<"}\n";
} catch(const std::exception &e) { std::cerr<<e.what()<<'\n';return 2; }
