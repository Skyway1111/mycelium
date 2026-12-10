// The existing lattice filter, chart and forward permutation define the benchmark.
#define main unused_lattice_driver
#include "../xsetseed_astra_w3_lll/solver.cpp"
#undef main
#include <map>
#include <climits>

using Sparse = std::vector<std::pair<int,int>>;
struct Node {
    Sparse sum;
    int left=-1, right=-1, anchor=-1;
};
Sparse plus(const Sparse& a, const Sparse& b) {
    Sparse out;
    size_t i=0,j=0;
    while (i<a.size() || j<b.size()) {
        if (j==b.size() || (i<a.size() && a[i].first<b[j].first)) out.push_back(a[i++]);
        else if (i==a.size() || b[j].first<a[i].first) out.push_back(b[j++]);
        else { out.emplace_back(a[i].first,a[i].second+b[j].second); ++i; ++j; }
    }
    return out;
}
int dot(const Sparse& u, const Sparse& v) {
    int total=0;
    for (auto [key,weight] : u) {
        auto p=std::lower_bound(v.begin(),v.end(),std::pair{key,INT_MIN});
        if (p!=v.end() && p->first==key) total+=weight*p->second;
    }
    return total;
}
int build(const std::vector<int>& ids, int l,int r, const std::vector<int>& tags,
          const std::vector<Sparse>& vs, std::vector<Node>& tree) {
    int root=tree.size(); tree.emplace_back();
    if (r-l==1) { tree[root].anchor=ids[l]; tree[root].sum=vs[tags[ids[l]]]; }
    else {
        int m=(l+r)/2, i=build(ids,l,m,tags,vs,tree),j=build(ids,m,r,tags,vs,tree);
        tree[root]={plus(tree[i].sum,tree[j].sum),i,j,-1};
    }
    return root;
}
int main(int argc,char** argv) try {
    if (argc!=3) return 2;
    int n=std::stoi(argv[1]);
    if (n<12 || n>24) return 2;
    std::string family=argv[2];
    Model f(n);
    int k=std::max(1,f.a/4), r=std::max(0,n-2*f.b-k), D=1<<r;
    U g=G & f.m;
    if (family=="overlap") {
        g=0;
        for (int j=f.a;j<n;j+=2) g|=1ull<<j;
    }
    U rng=1009*n;
    U plant=randword(rng)&f.m;
    auto rows=sample(n,rng,family,Pair{f.f(plant+g),f.f(plant)});
    if (family=="singular") for (auto& row:rows) row.t=randword(rng)&1;
    auto graph=eliminate(rows,n);
    Split chart(n,k,graph.axes);
    Filter filter(n,k,"../xsetseed_astra_w4_ylang/phases.txt");
    std::vector<std::vector<int>> w(D,std::vector<int>(D));
    for (int x=0;x<D;x++) for (int y=0;y<D;y++) for (int c=0;c<=1;c++)
        ++w[x^y][((x+g)^(y+(g>>f.a)+c))&(D-1)];
    std::vector<Sparse> us(D),vs(D);
    for (int x=0;x<D;x++) for (int j=0;j<D;j++) {
        int delta=w[x][j]-(j?w[x][j&(j-1)]:0);
        if (delta) us[x].emplace_back(j,delta);
        if (!j || (j<=x && x<j+(j&-j))) vs[x].emplace_back(j,1);
    }
    for (int i=0;i<D;i++) for (int j=0;j<D;j++)
        if (dot(us[i],vs[j])!=w[i][j]) throw std::logic_error("factor");
    int N=1<<(k-chart.shared);
    std::vector<Pair> L(N),H(N),common(1<<chart.shared);
    for (int i=0;i<N;i++) {
        L[i]=at(chart.axes,U(i)<<chart.shared);
        H[i]=at(chart.axes,U(i)<<k);
    }
    for (int i=0;i<int(common.size());i++) common[i]=at(chart.axes,i);
    std::vector<int> tags(N);
    std::vector<Vec> coords(N);
    auto cell=[&](Vec v) { for(int i=0;i<3;i++) v[i]>>=filter.ax[i].shift; return v; };
    U blocks=1ull<<(n-chart.inner), queries=0, zeros=0, reported=0;
    Pair base=graph.origin;
    std::vector<U> hits,truth;
    for (U block=0;block<blocks;block++) {
        std::map<Vec,std::vector<int>> cells;
        for (int i=0;i<N;i++) {
            U v=filter.anchor(f,base.h^H[i].h,true);
            tags[i]=v&(D-1); coords[i]=filter.tag(v-g);
            cells[cell(coords[i])].push_back(i);
        }
        std::vector<Node> tree;
        std::map<Vec,int> roots;
        for (const auto& [id,list]:cells) roots[id]=build(list,0,list.size(),tags,vs,tree);
        for (int j=0;j<N;j++) {
            U v=filter.anchor(f,base.l^L[j].l,true);
            const auto& row=us[v&(D-1)];
            Vec coord=filter.tag(v), bin=cell(coord);
            auto visit=[&](auto&& self,int h)->void {
                ++queries;
                int total=dot(row,tree[h].sum);
                if (total<0) throw std::logic_error("negative mass");
                if (!total) { ++zeros; return; }
                if (tree[h].anchor<0) { self(self,tree[h].left); self(self,tree[h].right); return; }
                ++reported;
                int i=tree[h].anchor;
                if (!filter.pass(coords[i],coord)) return;
                Pair partial=base^L[j]^H[i];
                for (auto s:common) {
                    Pair p=partial^s;
                    U u=f.u(p.l);
                    if (f.f(u+g)==p.h) hits.push_back(u);
                }
            };
            auto nb=[&](int a,int d){return (bin[a]+d-1)&(filter.ax[a].bins-1);};
            for (int x=0;x<int(std::min<U>(3,filter.ax[0].bins));x++)
                for (int y=0;y<int(std::min<U>(3,filter.ax[1].bins));y++)
                    for (int z=0;z<int(std::min<U>(3,filter.ax[2].bins));z++) {
                        auto it=roots.find({nb(0,x),nb(1,y),nb(2,z)});
                        if (it!=roots.end()) visit(visit,it->second);
                    }
        }
        if (block+1<blocks) base=base^chart.axes[chart.inner+std::countr_zero(block+1)];
    }
    for (U u=0;u<=f.m;u++) {
        U l=f.f(u),h=f.f(u+g);
        bool ok=true;
        for (auto row:rows)
            if ((std::popcount(l&row.l)^std::popcount(h&row.h)^row.t)&1) {ok=false; break;}
        if (ok) truth.push_back(u);
    }
    std::sort(hits.begin(),hits.end());
    if (hits!=truth) throw std::logic_error("forward oracle mismatch");
    std::cout<<"{\"n\":"<<n<<",\"family\":\""<<family<<"\",\"r\":"<<r<<",\"queries\":"<<queries
             <<",\"pruned\":"<<zeros<<",\"reported\":"<<reported<<",\"solutions\":"<<hits.size()<<"}\n";
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
