// Affine elimination for Theorem 1. All masks live in the physical word coordinates.
using Wide=__uint128_t;
static Wide pack(Pair x){return Wide(x[0])|(Wide(x[1])<<64);}
static Pair split(Wide x){return {U(x),U(x>>64)};}
static int high_bit(Wide x){return U(x>>64)?63+std::bit_width(U(x>>64)):int(std::bit_width(U(x)))-1;}
struct Map {
    std::array<U,64> image{};
    std::array<Wide,64> preimage{};
    std::vector<Wide> null;
    int rank=0;
    void insert(U column,Wide raw){
        while(column){
            int j=std::bit_width(column)-1;
            if(!image[j]){image[j]=column;preimage[j]=raw;rank++;return;}
            column^=image[j];raw^=preimage[j];
        }
        null.push_back(raw);
    }
    bool solve(U residual,Wide& raw) const {
        while(residual){
            int j=std::bit_width(residual)-1;
            if(!image[j]) return false;
            residual^=image[j];raw^=preimage[j];
        }
        return true;
    }
};
template<class Emit> static void affine(const std::vector<Wide>& basis,Wide start,Emit emit){
    auto visit=[&](auto&& self,int i,Wide value)->void{
        if(!i){emit(value);return;}
        self(self,i-1,value);self(self,i-1,value^basis[i-1]);
    };
    visit(visit,int(basis.size()),start);
}
static int rank_run(bool verify){
    int n,k,d,t,whole=1;U I,J,G,target=0;
    if(!(std::cin>>n>>k>>d>>t>>I>>J>>G)) return 1;
    if(verify) std::cin>>whole;
    else std::cin>>target;
    if(n<12 || n>64 || (verify && whole && n>24) || k<=0 || k>d || d>(27*n+32)/64 ||
       t<0 || t>d || t>16 || d-t>16) return 2;
    Mixer m(n,k,I,J,G);Counts c;Chart graph;
    if(verify) graph.base=raw_pair(std::cin);
    for(int i=0;i<n;i++) graph.rows.push_back(raw_pair(std::cin));
    if(!std::cin) return 3;
    Map all,coarse_map,fine_map;
    for(int s=0;s<2;s++) for(int i=0;i<n;i++){
        Wide bit=Wide(1)<<(64*s+i);
        U column=syndrome(graph.rows,split(bit));
        all.insert(column,bit);
        if(i>=n-d) coarse_map.insert(column,bit);
        if(i>=n-k) fine_map.insert(column,bit);
    }
    if(all.rank!=n) throw std::runtime_error("rank deficient observation");
    if(verify) target=syndrome(graph.rows,graph.base);
    Wide low=pack({mask(n-d),mask(n-d)}),base=0;
    if(!all.solve(target,base)) return 4;
    std::array<Wide,128> piv{};
    std::vector<Wide> projected;
    for(Wide v:all.null){
        v &= low;
        while(v){
            int j=high_bit(v);
            if(!piv[j]){projected.push_back(v);piv[j]=v;break;}
            v^=piv[j];
        }
    }
    if(int(projected.size())!=n-2*d+coarse_map.rank) return 5;
    Profiles prof(m,c,d,t,d-k);
    V all_seeds;U lifts=0;
    auto process=[&](Wide low_pair){
        Pair raw=split(low_pair);
        U wl=m.base(raw[0],d),wh=m.base(raw[1],d);
        std::set<Pair> fine,reference;
        coarse(m,wl,wh,prof,c,[&](U l,U h){
            fine.insert({m.K2*(wl|(l<<(n-d)))&mask(n-k),m.K2*(wh|(h<<(n-d)))&mask(n-k)});
        });
        std::set<Pair> det,want_det;
        V seeds,want_seeds;
        for(auto x:fine){
            Wide raw0=pack(x);
            if(!fine_map.solve(target^syndrome(graph.rows,x),raw0)) continue;
            affine(fine_map.null,raw0,[&](Wide value){
                lifts++;
                Pair y=split(value);
                U l=m.v(y[0]);
                if(m.circ(m.v(y[1])-l-m.G)>m.W) return;
                if(verify) det.insert(y);
                U u=undo(l,m.a);
                if(m.mix(u+m.G)==y[1]){
                    if(verify) seeds.push_back(u);
                    else std::cout<<u<<"\n";
                }
            });
        }
        if(!verify) return;
        WordLists words;
        for(int s=0;s<2;s++) for(U z=0;z<(U(1)<<d);z++){
            U x=raw[s]|(z<<(n-d));
            words[s].push_back({(m.v(x)-(s?m.G:0))&m.word,x&mask(n-k)});
        }
        sweep_words(m,words,c,[&](U l,U h){reference.insert({l,h});});
        if(fine!=reference) throw std::runtime_error("projected fine-pair set");
        Wide start=low_pair;
        if(!coarse_map.solve(target^syndrome(graph.rows,raw),start)) throw std::runtime_error("empty projected base");
        affine(coarse_map.null,start,[&](Wide value){
            c.oracle_chart_pairs++;
            Pair x=split(value);
            U h=m.v(x[1]);
            if(m.circ(h-m.v(x[0])-G)<=m.W) want_det.insert(x);
            U u=(undo(h,m.a)-G)&m.word;
            if(m.mix(u)==x[0]) want_seeds.push_back(u);
        });
        std::sort(seeds.begin(),seeds.end());std::sort(want_seeds.begin(),want_seeds.end());
        if(det!=want_det || seeds!=want_seeds) throw std::runtime_error("projected physical set");
        all_seeds.insert(all_seeds.end(),seeds.begin(),seeds.end());
        c.ex+=fine.size();c.det+=det.size();c.seeds+=seeds.size();c.tiles++;
    };
    if(whole) affine(projected,base&low,process);
    else process(pack(graph.base)&low);
    if(!verify) return 0;
    if(whole){
        std::sort(all_seeds.begin(),all_seeds.end());
        if(all_seeds!=forward(m,graph,c)) throw std::runtime_error("projected forward oracle");
    }
    std::cout<<"{\"R_d\":"<<coarse_map.rank<<",\"R_k\":"<<fine_map.rank<<",\"base_dimension\":"
             <<projected.size()<<",\"bases\":"<<c.tiles<<",\"fine_pairs\":"<<c.ex<<",\"true_lifts\":"
             <<lifts<<",\"det\":"<<c.det<<",\"seeds\":"<<c.seeds<<",\"probes\":"<<c.probes
             <<",\"representatives\":"<<c.representatives<<",\"oracle_chart_pairs\":"<<c.oracle_chart_pairs
             <<",\"oracle_completions\":"<<c.oracle_completions<<",\"oracle_seeds\":"<<c.oracle_seeds<<"}\n";
    return 0;
}
