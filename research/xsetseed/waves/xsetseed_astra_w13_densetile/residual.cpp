// Reuse the audited joint grid, word oracle and affine chart from Wave 12B.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type" // The archived entry uses main's implicit return.
#define main wave12_joint_entry
#include "../xsetseed_astra_w12_jointtile/joint.cpp"
#undef main
#pragma GCC diagnostic pop

struct Unequal {
    const Mixer& m;
    Counts& c;
    std::array<int,2> res;
    int y;
    JointGrid grid;
    std::map<U,V> tables;
    Unequal(const Mixer& m,Counts& c,int l,int h,const std::vector<Axis>& axes)
        :m(m),c(c),res{l,h},y(std::max(l,h)),grid(m,c,y,axes) {}
    const V& table(U lt,U ht) {
        U key=0;
        for(int i=0;i<y;i++) {
            int a=(i<y-res[0])?4:((lt>>(2*i))&3);
            int b=(i<y-res[1])?4:((ht>>(2*i))&3);
            if(a>b) std::swap(a,b);
            key|=U(5*a+b)<<(5*i);
        }
        auto [it,fresh]=tables.try_emplace(key);
        auto& sums=it->second;
        if(fresh) {
            sums.push_back(0);
            for(int i=0;i<y;i++) {
                int code=(key>>(5*i))&31,a=code/5,b=code%5;
                U wa=m.weight(y,i,a),wb=b==4?0:m.weight(y,i,b);
                size_t end=sums.size();
                for(size_t j=0;j<end;j++) {
                    U v=sums[j];
                    sums.push_back((v+wa)&m.word);
                    if(b!=4) {
                        if(b!=a) sums.push_back((v+wb)&m.word);
                        sums.push_back((v+wa+wb)&m.word);
                    }
                }
            }
            std::sort(sums.begin(),sums.end()); c.table_terms+=sums.size();
        }
        return sums;
    }
    Edges report(const Tile& tile) {
        std::array<std::vector<Record>,2> records;
        for(int s=0;s<2;s++) for(int id=0;id<tile.N;id++) {
            U w=m.base(tile.own[s][id],m.k);
            for(int t=0;t<(1<<(m.k-res[s]));t++) {
                U v=undo(w|(U(t)<<(m.n-m.k)),m.b);
                records[s].push_back({v,m.profile(v,y),id});
            }
        }
        c.records+=records[0].size()+records[1].size();
        std::unordered_map<Key,std::vector<int>,Hash> buckets;
        for(size_t j=0;j<records[1].size();j++) grid.keys(records[1][j],false,[&](Key k){buckets[k].push_back(j);});
        std::vector<int> seen(records[1].size(),-1); Edges out;
        U complement=res[0]?undo(mask(res[0])<<(m.n-res[0]),m.b):0;
        for(size_t i=0;i<records[0].size();i++) {
            auto l=records[0][i];
            grid.keys(l,true,[&](Key k){
                ++c.lookups; auto it=buckets.find(k);if(it==buckets.end()) return;
                for(int j:it->second) {
                    if(seen[j]==int(i)) continue;
                    seen[j]=i;auto h=records[1][j];int edge=l.id*tile.N+h.id;
                    if(out.contains(edge)) continue;
                    ++c.probes;
                    const auto& sums=table(l.types,h.types);
                    U ctr=m.G-m.I*(h.y-(l.y^complement));
                    U lo=(ctr-m.W)&m.word,hi=(ctr+m.W)&m.word;
                    auto pos=std::lower_bound(sums.begin(),sums.end(),lo);
                    if((lo<=hi && pos!=sums.end() && *pos<=hi) ||
                       (lo>hi && (pos!=sums.end() || sums.front()<=hi))) out.insert(edge);
                }
            });
        }
        return out;
    }
};
int main(int argc,char** argv) try {
    bool audit=argc<2 || std::string_view(argv[1])!="solve";
    int n,k,l,h,whole,naxes;U I,J,G;
    std::cin>>n>>k>>l>>h>>whole>>I>>J>>G>>naxes;
    if(n<12||n>64||k<1||k>12||std::min(l,h)<0||std::max(l,h)>k||
       std::max(l,h)>12||naxes<0||naxes>4||(audit&&whole&&n>24)) return 2;
    std::vector<Axis> axes(naxes);
    for(auto& x:axes) std::cin>>x.q>>x.s>>x.w;
    Chart graph;graph.base=raw_pair(std::cin);
    for(auto [vec,size]:{std::pair{&graph.p,k},{&graph.q,k},{&graph.z,n-2*k},{&graph.rows,n}})
        for(int i=0;i<size;i++) vec->push_back(raw_pair(std::cin));
    if(!std::cin) return 3;
    Counts c; Mixer m(n,k,I,J,G); Unequal reporter(m,c,l,h,axes);
    auto p=Chart::span(graph.p),q=Chart::span(graph.q);
    U blocks=0; V all;
    auto report=[&](Pair z) {
        ++blocks;
        Tile tile(m,p,q,{z[0]^graph.base[0],z[1]^graph.base[1]});
        auto found=reporter.report(tile);
        if(audit && found!=sweep(m,tile,c)) throw std::runtime_error("unequal existential edge set");
        c.ex+=found.size();V got,want;
        for(int id:found) {
            auto x=tile.actual(id/tile.N,id%tile.N);U u=undo(m.v(x[0]),m.a);
            if(m.mix(u+m.G)==x[1]) {
                if(audit) got.push_back(u); else std::cout<<u<<'\n';
            }
        }
        if(!audit) return;
        for(int i=0;i<tile.N;i++) for(int j=0;j<tile.N;j++) {
            auto x=tile.actual(i,j);U u=(undo(m.v(x[1]),m.a)-m.G)&m.word;
            if(m.mix(u)==x[0]) want.push_back(u);
        }
        std::sort(got.begin(),got.end());std::sort(want.begin(),want.end());
        if(got!=want) throw std::runtime_error("unequal seed set");
        all.insert(all.end(),got.begin(),got.end());c.oracle_chart_pairs+=U(tile.N)*tile.N;
    };
    auto walk=[&](auto&& self,int i,Pair z)->void {
        if(i==0) {report(z);return;}
        self(self,i-1,z);
        self(self,i-1,{z[0]^graph.z[i-1][0],z[1]^graph.z[i-1][1]});
    };
    walk(walk,whole?int(graph.z.size()):0,{});
    if(!audit) return 0;
    if(whole) {std::sort(all.begin(),all.end());if(all!=forward(m,graph,c)) throw std::runtime_error("forward set");}
    std::cout<<"{\"tiles\":"<<blocks<<",\"records\":"<<c.records<<",\"lookups\":"<<c.lookups
             <<",\"probes\":"<<c.probes<<",\"terms\":"<<c.table_terms<<",\"existential\":"<<c.ex
             <<",\"pairs\":"<<c.oracle_chart_pairs<<",\"oracle\":"<<c.oracle_seeds
             <<",\"completions\":"<<c.oracle_completions<<",\"seeds\":"<<all.size()<<"}\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
