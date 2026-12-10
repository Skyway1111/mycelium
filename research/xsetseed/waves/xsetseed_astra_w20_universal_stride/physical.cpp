// Run several geometric passes on the same affine section and compare their union.
#include <bits/stdc++.h>
namespace prior {
#include "../xsetseed_astra_w19_rectjoin/join.cpp"
}
using namespace prior;

Index read_index(std::istream& in,int n,int g,U stride) {
    Index ix{mask(n-g),0,stride,{},{}};
    int axes,factors;in>>ix.seen>>axes;
    if(axes<1||axes>3)throw std::runtime_error("axis count");
    for(int i=0;i<axes;++i){U q;int s;in>>q>>s;ix.axes.emplace_back(q,s);}
    in>>factors;
    for(int i=0;i<factors;++i){
        Factor f;int spans,width=0;in>>spans;
        for(int j=0;j<spans;++j){int h,c;in>>h>>c;if(c<1||h<0||h+c>n||(ix.seen&mask(h+c))!=mask(h+c))throw std::runtime_error("hidden digit");width+=c;f.spans.emplace_back(h,c);}
        if(width>25)throw std::runtime_error("native table width");
        for(auto& table:f.keys){table.resize(1u<<width);for(auto& row:table){int count;in>>count;row.resize(count);for(int& x:row)in>>x;}}
        ix.factors.push_back(std::move(f));
    }
    return ix;
}
int main(int argc,char** argv) try {
    if(argc!=2)throw std::runtime_error("expected a case file");
    std::ifstream in(argv[1]);int n,g,bits,count;U state,G,k1,k2;std::string kind;
    in>>n>>g>>bits>>state>>kind>>G>>k1>>k2>>count;
    if(n<8||n>64||bits>n||g<0||g>20||count<1)throw std::runtime_error("invalid dimensions");
    Mix mix(n,k1,k2);std::vector<Index> passes;
    for(int i=0;i<count;++i)passes.push_back(read_index(in,n,g,G));
    U plant=randword(state)&mix.m;Pair planted{.h=mix.forward(plant+G),.l=mix.forward(plant)};
    std::vector<Row> rows(n);
    if(kind=="file"){for(auto& r:rows)in>>r.l>>r.h>>r.t;}
    else{rows=sample(n,state,kind=="empty"?"overlap":kind,planted);if(kind=="empty")rows[0].t^=1;}
    if(!in)throw std::runtime_error("invalid case file");
    auto space=eliminate(rows,n);Split split(n,g,space.axes);
    if(bits<split.inner)throw std::runtime_error("short affine section");
    Pair origin=(kind=="file"||kind=="empty")?space.origin:planted^at(split.axes,randword(state)&mask(bits));
    std::set<U> solutions;Counts counts;
    for(const auto& ix:passes){auto found=join(mix,ix,split,origin,bits,counts);solutions.insert(found.begin(),found.end());}
    if(kind=="file"){for(U u:solutions)std::cout<<u<<'\n';return 0;}
    std::set<U> oracle;Wide limit=Wide(1)<<bits;
    if(bits==n){
        U lut[2][8][256]{},target=0;
        for(int j=0;j<n;++j){target|=U(rows[j].t)<<j;for(int b=0;b<n;++b)for(int side:{0,1})lut[side][b/8][1<<(b%8)]|=(((side?rows[j].h:rows[j].l)>>b)&1)<<j;}
        for(auto& side:lut)for(auto& byte:side)for(int x=1;x<256;++x)if(x&(x-1))byte[x]=byte[x&(x-1)]^byte[x&-x];
        for(Wide i=0;i<limit;++i){U u=U(i),x=mix.forward(u),y=mix.forward(u+G),t=0;for(int j=0;j<(n+7)/8;++j){t^=lut[0][j][x&255]^lut[1][j][y&255];x>>=8;y>>=8;}if(t==target)oracle.insert(u);}
    } else {
        Pair pt=origin;for(Wide i=0;i<limit;++i){U u=(mix.reverse(pt.h)-G)&mix.m;if(mix.forward(u)==pt.l)oracle.insert(u);if(i+1<limit)pt=pt^split.axes[std::countr_zero(U(i+1))];}
    }
    if(oracle!=solutions||(kind!="empty"&&!oracle.contains(plant)))throw std::runtime_error("sorted answer lists differ");
    std::cout<<n<<','<<g<<','<<bits<<','<<kind<<','<<count<<','<<counts.posts<<','<<counts.tests<<','<<counts.lifts<<','<<solutions.size()<<'\n';
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
