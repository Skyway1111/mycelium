#include "../xsetseed_astra_w2_invgraph/common.hpp"
#include <chrono>
#include <fstream>
#include <sstream>
#include <iostream>
#include <string>
#include <filesystem>
using Wide=unsigned __int128;
using Vec=std::array<U,3>;
using Signed=__int128;
struct Envelope {std::array<Signed,3> lo{},hi{};};
using Clock=std::chrono::steady_clock;
std::string dec(Wide x){
    std::string s;do{s.push_back(char('0'+x%10));x/=10;}while(x);
    return std::string(s.rbegin(),s.rend());
}
struct Row {U l,h;int t;};
struct Graph {Pair origin;Basis axes;};
Graph eliminate(std::vector<Row> rows,int n){
    std::vector<int> piv(2*n,-1);int rank=0;
    auto bit=[&](Row r,int j){return j<n?(r.l>>j&1):(r.h>>(j-n)&1);};
    for(int j=0;j<2*n&&rank<n;++j){
        int i=rank;while(i<n&&!bit(rows[i],j))++i;
        if(i==n)continue;
        std::swap(rows[i],rows[rank]);
        for(int h=0;h<n;++h)if(h!=rank&&bit(rows[h],j)){
            rows[h].l^=rows[rank].l;rows[h].h^=rows[rank].h;rows[h].t^=rows[rank].t;
        }piv[j]=rank++;
    }
    if(rank!=n)throw std::runtime_error("combined matrix lacks full rank");
    auto set=[&](Pair& p,int j){if(j<n)p.l|=1ull<<j;else p.h|=1ull<<(j-n);};
    Graph g{};int a=0;
    for(int j=0;j<2*n;++j){
        if(piv[j]>=0){if(rows[piv[j]].t)set(g.origin,j);}
        else{auto& p=g.axes[a++];set(p,j);for(int t=0;t<2*n;++t)if(piv[t]>=0&&bit(rows[piv[t]],j))set(p,t);}
    }
    return g;
}
std::vector<Row> sample(int n,U& seed,const std::string& family,Pair plant){
    auto A=random_matrix(n,seed),B=random_matrix(n,seed),C=random_matrix(n,seed);
    std::vector<Row> rows(n);
    // Disjoint left/right image defects preserve combined rank under dense basis changes.
    for(int j=0;j<n;++j){
        U l=A.col[j],h=B.col[j];
        if(family=="singular"){l&=~3ull;h&=~12ull;}
        else if(family=="overlap"){l=h=1ull<<j;}
        else if(family!="regular")throw std::runtime_error("unknown family");
        l=lin(C.col,l);h=lin(C.col,h);
        for(int i=0;i<n;++i){
            rows[i].l|=((l>>i)&1)<<j;rows[i].h|=((h>>i)&1)<<j;
        }
    }
    for(auto& r:rows)r.t=(std::popcount(r.l&plant.l)^std::popcount(r.h&plant.h))&1;
    return rows;
}
struct Axis {U q,r;int shift;U bins;};
struct Filter {
    std::array<Axis,3> ax{};U m,clear;int bits;
    Filter(int n,int k,const std::string& file):m(mask(n-k)),clear(m),bits(n-k){
        std::ifstream f(file);int a,b;Vec q,r;bool found=false;
        while(f>>a>>b>>q[0]>>r[0]>>q[1]>>r[1]>>q[2]>>r[2])if(a==n&&b==k){
            for(int j=0;j<3;++j){
                int s=std::min<int>(bits,std::bit_width(r[j]?r[j]-1:0));
                ax[j]={q[j],r[j],s,1ull<<(bits-s)};
            }found=true;break;
        }
        if(!found)throw std::runtime_error("generate the requested (n,k) phase before running");
        int bshift=(27*n+32)/64;
        for(int d=bshift;d<n;d+=bshift){int lo=std::max(0,n-k-d);clear&=~(mask(n-d-lo)<<lo);}
    }
    U anchor(const Model& f,U x,bool cleared)const{
        U y=f.unshift((x*I2)&m,f.b);
        return I1*(cleared?(y&clear):y);
    }
    Vec tag(U anchor)const{return {anchor*ax[0].q&m,anchor*ax[1].q&m,anchor*ax[2].q&m};}
    Envelope envelope(const Model& f,U x,int k)const{
        U y=f.unshift((x*I2)&m,f.b);Envelope out;
        for(int j=0;j<3;++j){
            std::array<Signed,10> delta{};Signed baseline=0;
            for(int d=f.b;d<f.n;d+=f.b){
                int s=std::max(0,f.n-k-d),skip=std::max(0,d+k-f.n);
                U z=((ax[j].q*I1)<<s)&m;Signed e=z>m/2?Signed(z)-Signed(m)-1:z;
                U alpha=(y>>s)&mask(k-skip);baseline+=e*alpha;
                for(int t=skip;t<k;++t){
                    Signed value=e*(Signed(1)<<(t-skip));
                    delta[t]+=((alpha>>(t-skip))&1)?-value:value;
                }
            }
            out.lo[j]=out.hi[j]=baseline;
            for(auto v:delta){out.lo[j]+=std::min<Signed>(0,v);out.hi[j]+=std::max<Signed>(0,v);}
        }
        return out;
    }
    bool overlap(Vec a,Vec b,const Envelope& h,const Envelope& l,U W)const{
        for(int j=0;j<3;++j){
            Signed center=(a[j]-b[j])&m,r=Signed(ax[j].q)*W;
            Signed lo=center+h.lo[j]-l.hi[j]-r,hi=center+h.hi[j]-l.lo[j]+r;
            U dist=U(-lo)&m;if(Signed(dist)>hi-lo)return false;
        }return true;
    }
    bool pass(Vec a,Vec b)const{
        for(int j=0;j<3;++j){U d=(a[j]-b[j])&m;if(std::min(d,-d&m)>ax[j].r)return false;}return true;
    }
};
struct Entry {Vec t;int id;};
struct Cell {Vec bin;int id;};
int main(int argc,char**argv)try{
    if(argc<6)throw std::runtime_error("solver n k slice_bits seed regular|singular|overlap|file [row_file] [aligned_start]");
    int n=std::stoi(argv[1]),k=std::stoi(argv[2]),p=std::stoi(argv[3]);
    U seed=std::stoull(argv[4],nullptr,0),seed0=seed;std::string family=argv[5];
    if(n<12||n>64||p<0||p>n||k<1||k>10||2*k>p)throw std::runtime_error("unsupported dimensions");
    bool file=family=="file",coupled=std::getenv("COUPLED")!=nullptr,cleared=coupled||std::getenv("CLEAR_WINDOWS")!=nullptr;
    Model f(n);U plant=randword(seed)&f.m;Pair planted{f.f(plant+G),f.f(plant)};
    std::vector<Row> rows;
    if(file){
        if(argc<7)throw std::runtime_error("missing row file");std::ifstream in(argv[6]);
        for(int i=0;i<n;++i){Row r;if(!(in>>std::hex>>r.l>>r.h>>r.t)||r.t<0||r.t>1||((r.h|r.l)&~f.m))throw std::runtime_error("invalid matrix row");rows.push_back(r);}
        std::string extra;if(in>>extra)throw std::runtime_error("extra rows");
    }else rows=sample(n,seed,family,planted);
    Graph g=eliminate(rows,n);Split split(n,k,g.axes);U first=(file&&argc>7)?std::stoull(argv[7],nullptr,0):0;
    if((first&mask(p))||(first&~mask(n)))throw std::runtime_error("invalid aligned start");
    Pair origin=file?g.origin^at(split.axes,first):planted;
    if(!file)origin=origin^at(split.axes,randword(seed)&mask(p));
    auto root=std::filesystem::canonical("/proc/self/exe").parent_path();
    Filter filter(n,k,(root/(cleared?"clear_phases.txt":"phases.txt")).string());
    int w=1<<(k-split.shared),z=1<<split.shared;
    std::vector<Pair> row(w),col(w),shared(z);
    for(int i=0;i<w;++i){row[i]=at(split.axes,U(i)<<split.shared);col[i]=at(split.axes,U(i)<<k);}
    for(int i=0;i<z;++i)shared[i]=at(split.axes,i);
    std::vector<Envelope> envelopes(coupled?w:0);
    std::vector<Cell> cells(w);std::vector<Vec> tags(w);
    Wide grid_size=1;for(auto a:filter.ax){grid_size*=a.bins;if(grid_size>Wide(n)*n*w)break;}
    bool dense=grid_size<=Wide(n)*n*w;
    std::vector<int> heads(dense?size_t(grid_size):0,-1),next(w);std::vector<size_t> occupied(w);
    auto slot=[&](Vec b){return (b[0]*filter.ax[1].bins+b[1])*filter.ax[2].bins+b[2];};
    U blocks=1ull<<(p-split.inner);
    Wide solution_count=0,pairs=0,leaves=0,probes=0,bin_hits=0,d_pass=0,bdd_pass=0;
    // Optional exact native support dictionary from the preceding wave.
    std::vector<unsigned char> dict;
    if(n==64){std::ifstream in(root/"../xsetseed_astra_comb4/D36.bin",std::ios::binary);
        if(in)dict.assign(std::istreambuf_iterator<char>(in),{});
        if(!dict.empty()&&dict.size()!=1490984)throw std::runtime_error("unexpected D36 dictionary");}
    auto support=[&](U d){U low=d&mask(36);auto ri=dict[40+59*16384+(low>>17)];
        return (dict[40+ri*16384+((low&mask(17))>>3)]>>(low&7))&1;};
    std::vector<U> hits,oracle;Pair base=origin;
    Vec shift_mask{};
    if(auto input=std::getenv("GRID_SHIFTS")){
        std::istringstream parsed(input);
        if(!(parsed>>std::hex>>shift_mask[0]>>shift_mask[1]>>shift_mask[2]))throw std::runtime_error("GRID_SHIFTS needs three hexadecimal words");
    }
    auto start=Clock::now();
    for(U block=0;block<blocks;++block){
        Vec offset{randword(seed)&filter.m,randword(seed)&filter.m,randword(seed)&filter.m};
        for(int j=0;j<3;++j)offset[j]=(offset[j]^shift_mask[j])&filter.m;
        for(int i=0;i<w;++i){
            if(coupled)envelopes[i]=filter.envelope(f,base.l^row[i].l,k);
            tags[i]=filter.tag(filter.anchor(f,base.l^row[i].l,cleared));Vec bin;
            for(int j=0;j<3;++j)bin[j]=((tags[i][j]+offset[j])&filter.m)>>filter.ax[j].shift;
            if(dense){auto h=slot(bin);occupied[i]=h;next[i]=heads[h];heads[h]=i;}
            else cells[i]={bin,i};
        }
        if(!dense)std::sort(cells.begin(),cells.end(),[](const Cell& x,const Cell& y){return x.bin<y.bin;});
        for(int i=0;i<w;++i){
            Vec t=filter.tag(filter.anchor(f,base.h^col[i].h,cleared)-G);
            Envelope env;if(coupled)env=filter.envelope(f,base.h^col[i].h,k);
            U coords[3][3];int len[3];
            for(int j=0;j<3;++j){
                auto ax=filter.ax[j];U b=((t[j]+offset[j])&filter.m)>>ax.shift;
                len[j]=std::min<U>(3,ax.bins);for(int h=0;h<len[j];++h)coords[j][h]=(b+h-1)&(ax.bins-1);
            }
            for(int j0=0;j0<len[0];++j0)for(int j1=0;j1<len[1];++j1)for(int j2=0;j2<len[2];++j2){
                ++probes;Vec key{coords[0][j0],coords[1][j1],coords[2][j2]};
                auto visit=[&](int id){
                    ++bin_hits;if(!filter.pass(t,tags[id]))return;
                    if(coupled&&!filter.overlap(t,tags[id],env,envelopes[id],2*((1ull<<(n-f.a))-1)))return;
                    ++pairs;Pair pair=base^col[i]^row[id];
                    for(auto sh:shared){
                        Pair leaf=pair^sh;++leaves;
                        U v=f.y(leaf.l)*I1,dd=(f.y(leaf.h)*I1-v)&f.m;
                        U circ=(dd-G)&f.m,lim=2*((1ull<<(n-f.a))-1);
                        if(std::min(circ,(-circ)&f.m)>lim)continue;
                        ++d_pass;if(!dict.empty()&&!support(dd))continue;++bdd_pass;
                        U u=f.unshift(v&f.m,f.a);
                        if(f.f(u+G)==leaf.h){++solution_count;if(file)std::cout<<std::hex<<u<<std::dec<<'\n';else hits.push_back(u);}
                    }
                };
                if(dense){for(int id=heads[slot(key)];id>=0;id=next[id])visit(id);}
                else{
                    auto it=std::lower_bound(cells.begin(),cells.end(),key,[](const Cell& e,const Vec& v){return e.bin<v;});
                    for(;it!=cells.end()&&it->bin==key;++it)visit(it->id);
                }
            }
        }
        if(dense)for(auto h:occupied)heads[h]=-1;
        if(block+1<blocks)base=base^split.axes[split.inner+std::countr_zero(block+1)];
    }
    double sec=std::chrono::duration<double>(Clock::now()-start).count(),refsec=0;
    if(!file){
        start=Clock::now();
        if(p==n){
            U lut[2][8][256]{},target=0;
            for(int i=0;i<n;++i){
                target|=U(rows[i].t)<<i;
                for(int j=0;j<n;++j)for(int side=0;side<2;++side)
                    lut[side][j/8][1<<(j%8)]|=(((side?rows[i].h:rows[i].l)>>j)&1)<<i;
            }
            for(auto& side:lut)for(auto& byte:side)for(int a=1;a<256;++a)if(a&(a-1))byte[a]=byte[a&(a-1)]^byte[a&-a];
            for(Wide z0=0;z0<(Wide(1)<<n);++z0){
                U u=z0,l=f.f(u),h=f.f(u+G),v=0;
                for(int j=0;j<(n+7)/8;++j){v^=lut[0][j][l&255]^lut[1][j][h&255];l>>=8;h>>=8;}
                if(v==target)oracle.push_back(u);
            }
        }else{
            base=origin;U size=1ull<<p;
            for(U i=0;i<size;++i){U u=(f.u(base.h)-G)&f.m;if(f.f(u)==base.l)oracle.push_back(u);
                if(i+1<size)base=base^split.axes[std::countr_zero(i+1)];}
        }
        refsec=std::chrono::duration<double>(Clock::now()-start).count();
        std::sort(hits.begin(),hits.end());std::sort(oracle.begin(),oracle.end());
        if(hits!=oracle||!std::binary_search(hits.begin(),hits.end(),plant))throw std::runtime_error("oracle disagreement");
    }
    std::ostream& os=file?std::cerr:std::cout;
    os<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"p\":"<<p<<",\"seed\":"<<seed0<<",\"family\":\""<<family<<"\",\"cleared\":"<<cleared<<",\"coupled\":"<<coupled
      <<",\"shared\":"<<split.shared<<",\"blocks\":"<<blocks<<",\"anchors\":"<<dec(Wide(2)*w*blocks)<<",\"grid_probes\":"<<dec(probes)
      <<",\"grid_candidates\":"<<dec(bin_hits)<<",\"matched_pairs\":"<<dec(pairs)<<",\"leaves\":"<<dec(leaves)
      <<",\"interval_pass\":"<<dec(d_pass)<<",\"support_pass\":"<<dec(bdd_pass)<<",\"seconds\":"<<sec<<",\"oracle_seconds\":"<<refsec<<",\"solution_count\":"<<dec(solution_count)<<",\"solutions\":[";
    for(size_t j=0;j<hits.size();++j)os<<(j?",":"")<<hits[j];os<<"]}\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}

