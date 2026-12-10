// Reuse the production matrix eliminator, affine sections, and opposite-output oracle.
#define main native_interval_main
#include "native.cpp"
#undef main
struct Tag {std::array<unsigned char,3> bin{};unsigned char low{};};
struct WordWork {Wide words=0,updates=0,checks=0,posts=0,hits=0,blocks=0,reads=0,writes=0,scalar=0,scalarRaw=0;};
struct WordJoin {
    int k;U keep,visible,mm;unsigned low;
    std::array<Dual,3> A{};
    std::array<unsigned,3> radius{};int active=0;
    std::array<unsigned,16> allowed{};
    bool use,early=false;unsigned area=0;
    std::array<unsigned,4> order{};
    std::array<unsigned,8> scalarPlan{};
    WordJoin(int cut,int resolution,const std::filesystem::path& dir):k(cut),visible(mask(std::max(0,10-cut))),mm(mask(64-cut)),low(visible+1){
        if(k<6||k>14||(resolution!=0&&resolution!=16&&resolution!=32))throw std::runtime_error("invalid numeric plan");
        U top=~mm;keep=~(top|(top>>27)|(top>>54));
        std::ifstream in(dir/"word-input.txt");bool found=false;int kk,res;U q,b,r;
        while(in>>kk>>res){
            for(unsigned j=0;j<3;j++){
                if(!(in>>q>>b>>r))throw std::runtime_error("incomplete axes");
                if(kk==k&&res==resolution&&2*r+1<b){
                    if(b>256 || active>=3)throw std::runtime_error("invalid axis");
                    A[active]={q,0,b,unsigned((64-k)-std::countr_zero(b))};radius[active++]=r;
                }
            }
            if(kk==k&&res==resolution){found=true;break;}
        }
        if(!found)throw std::runtime_error("plan absent");
        for(unsigned x=0;x<low;x++)for(unsigned y=0;y<low;y++)for(int e:{0,1})
            allowed[((x+G)^(y+(G>>30)+e))&visible]|=1u<<(x^y);
        for(unsigned h=0;h<low;h++)area+=std::popcount(allowed[h]);use=area<low*low;
    }
    void loadEarly(const std::filesystem::path& file){
        std::ifstream in(file);
        for(auto& g:order)in>>g;
        for(auto& choice:scalarPlan)in>>choice;
        if(!in||k!=7||active!=3||A[0].bins!=32||!use)throw std::runtime_error("invalid early-exit plan");
        auto sorted=order;std::sort(sorted.begin(),sorted.end());
        if(sorted!=std::array<unsigned,4>{0,1,2,3})throw std::runtime_error("invalid gate order");
        early=true;
    }
    Tag tag(U word,bool high)const{
        U w=word*I2&mm;U base=I1*((w^(w>>27)^(w>>54))&keep);
        Tag a{};a.low=base&visible;if(high)base-=G;
        for(int j=0;j<active;j++)a.bin[j]=((base*A[j].q)&mm)>>A[j].shift;
        return a;
    }
    template<class Emit>
    void run(const Section& s,WordWork& st,Emit emit)const{
        Model f(64);std::vector<Tag> l(s.l.size()),h(s.r.size());std::array<std::vector<U>,3> tab;
        std::vector<U> tmp;for(int j=0;j<active;j++){tab[j].resize(A[j].bins);if(tmp.size()<A[j].bins)tmp.resize(A[j].bins);}
        std::vector<U> row(use?low:0),raw(use?low:0);Pair root=s.root;
        U blocks=1ull<<s.outer.size(),stripes=(l.size()+63)/64,tests=active+unsigned(use);
        U bank=use?2*low+area:0;
        for(int j=0;j<active;j++)bank+=2*radius[j]+1+3*A[j].bins;
        bool direct=l.size()*h.size()*tests<stripes*h.size()*tests+l.size()*tests+stripes*bank;
        if(early)direct=scalarPlan[k-std::countr_zero(std::max(s.l.size(),s.r.size()))];
        for(U block=0;block<blocks;block++){
            ++st.blocks;st.posts+=l.size()+h.size();
            for(unsigned i=0;i<l.size();i++)l[i]=tag(root.l^s.l[i].l,false);
            for(unsigned j=0;j<h.size();j++)h[j]=tag(root.h^s.r[j].h,true);
            auto check=[&](unsigned i,unsigned v){
                for(auto sh:s.shared){
                    ++st.checks;Pair p=root^s.l[i]^s.r[v]^sh;U seed=f.u(p.l);
                    if(f.f(seed+G)==p.h){emit(seed);++st.hits;}
                }
            };
            if(direct&&early){
                for(unsigned v=0;v<h.size();v++)for(unsigned i=0;i<l.size();i++){
                    bool pass=true;
                    for(unsigned j:order){
                        ++st.scalar;
                        if(j==3){++st.scalarRaw;pass=(allowed[h[v].low]>>l[i].low)&1;}
                        else{
                            unsigned delta=(h[v].bin[j]-l[i].bin[j])&(A[j].bins-1);
                            pass=std::min<U>(delta,A[j].bins-delta)<=radius[j];
                        }
                        if(!pass)break;
                    }
                    if(pass)check(i,v);
                }
            }else if(direct){
                for(unsigned v=0;v<h.size();v++)for(unsigned i=0;i<l.size();i++){
                    bool pass=!use||((allowed[h[v].low]>>l[i].low)&1);
                    for(int j=0;j<active;j++){
                        unsigned delta=(h[v].bin[j]-l[i].bin[j])&(A[j].bins-1);
                        pass&=std::min<U>(delta,A[j].bins-delta)<=radius[j];
                    }
                    st.scalar+=tests;st.scalarRaw+=use;
                    if(pass)check(i,v);
                }
            }else for(unsigned first=0;first<l.size();first+=64){
                unsigned width=std::min<size_t>(64,l.size()-first);
                for(int j=0;j<active;j++){
                    unsigned B=A[j].bins,r=radius[j],maskB=B-1;std::fill_n(tmp.begin(),B,0);st.writes+=B;
                    for(unsigned i=0;i<width;i++)tmp[l[first+i].bin[j]]|=1ull<<i;
                    st.updates+=width;st.reads+=width;st.writes+=width;
                    U value=0;for(unsigned u=0;u<=2*r;u++)value^=tmp[(u-r)&maskB];st.reads+=2*r+1;
                    for(unsigned u=0;u<B;u++){tab[j][u]=value;value^=tmp[(u-r)&maskB]^tmp[(u+r+1)&maskB];}
                    st.writes+=B;st.reads+=2*B;
                }
                if(use){
                    std::fill(row.begin(),row.end(),0);st.writes+=low;
                    for(unsigned i=0;i<width;i++)row[l[first+i].low]|=1ull<<i;
                    st.updates+=width;st.reads+=width;st.writes+=width;
                    for(unsigned y=0;y<low;y++){
                        U word=0;for(unsigned m=allowed[y];m;m&=m-1){word|=row[std::countr_zero(m)];++st.reads;}
                        raw[y]=word;
                    }
                    st.writes+=low;
                }
                for(unsigned v=0;v<h.size();v++){
                    U bits=mask(width);if(use)bits&=raw[h[v].low];
                    for(int j=0;j<active;j++)bits&=tab[j][h[v].bin[j]];
                    st.words+=active+int(use);st.reads+=active+int(use);
                    while(bits){
                        unsigned i=first+std::countr_zero(bits);bits&=bits-1;
                        check(i,v);
                    }
                }
            }
            if(block+1<blocks)root=root^s.outer[std::countr_zero(block+1)];
        }
    }
};
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
#include "shuffle.hpp"
#endif
#include "projection.hpp"
int main(int argc,char**argv)try{
    if(argc==3&&(std::string(argv[1])=="rank-solve"||std::string(argv[1])=="rank-minecraft")){
        bool minecraft=std::string(argv[1])=="rank-minecraft";
        solve_projection(matrix_rows(argv[2],minecraft),[&](U u){print_seed(u,minecraft);});
        return 0;
    }
    if(argc<4)throw std::runtime_error("word audit k bins | word solve k bins matrix first bits");
    int k=std::stoi(argv[2]),res=std::stoi(argv[3]);auto dir=std::filesystem::canonical("/proc/self/exe").parent_path();
    WordJoin join(k,res,dir);std::string mode=argv[1];
    bool shuffle=mode.starts_with("shuffle-");
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
    std::unique_ptr<ShuffleJoin> packed;
    if(shuffle){packed=std::make_unique<ShuffleJoin>(join);mode.erase(0,8);}
#else
    if(shuffle)throw std::runtime_error("shuffle mode requires AVX-512 VBMI, BW and DQ");
#endif
    if(mode.starts_with("early-")){join.loadEarly(dir/"early-plan.txt");mode.erase(0,6);}
    if((mode=="solve"||mode=="minecraft")&&argc==7){
        bool minecraft=mode=="minecraft";
        auto s=matrix_section(k,argv[4],std::stoull(argv[5],nullptr,0),std::stoi(argv[6]),minecraft);
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
        if(packed){ShuffleWork w;packed->run(s,w,[&](U u){print_seed(u,minecraft);});return 0;}
#endif
        WordWork w;join.run(s,w,[&](U u){print_seed(u,minecraft);});return 0;}
    if(mode!="audit"&&mode!="overlaps")throw std::runtime_error("unknown mode");
    for(int kind=0;kind<(mode=="overlaps"?k+1:4);kind++){
        U rng=3142+kind+k;auto a=random_matrix(64,rng),b=random_matrix(64,rng);Basis basis{};
        for(unsigned i=0;i<64;i++)basis[i]={kind==2?a.col[i]:(kind==1&&i<3?0:a.col[i]),kind==2?a.col[i]:(kind==1&&i>=3&&i<6?0:b.col[i])};
        if(mode=="overlaps")for(int i=0;i<64;i++){
            int dest=i,swap=k-kind;
            if(i<swap)dest=i+64-swap;
            if(i>=64-swap)dest=i-64+swap;
            basis[i]={1ull<<i,1ull<<dest};
        }
        Split chart(64,k,basis);int c=chart.shared,bits=std::min(8,k-c),common=std::min(8,c),outer=18-2*bits-common;
        if(mode=="overlaps"&&c!=kind)throw std::runtime_error("wrong shared dimension");
        U plant=randword(rng);Model f(64);
        Section s{{f.f(plant+G),f.f(plant)},expand(chart.axes,c,bits),expand(chart.axes,k,bits),expand(chart.axes,0,common),{}};
        for(int j=0;j<outer;j++)s.outer.push_back(chart.axes[chart.inner+j]);
        if(kind==3&&mode!="overlaps")s.root={randword(rng),randword(rng)};
        s.root=s.root^s.l[randword(rng)%s.l.size()]^s.r[randword(rng)%s.r.size()];
        for(auto e:s.outer)if(randword(rng)&1)s.root=s.root^e;
        WordWork w;std::vector<U> sol;auto t0=Clock::now();
#if defined(__AVX512VBMI__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
        if(packed){
            ShuffleWork z;packed->run(s,z,[&](U u){sol.push_back(u);});auto t1=Clock::now();
            auto expected=oracle(s);auto t2=Clock::now();std::sort(sol.begin(),sol.end());
            if(sol!=expected||((mode=="overlaps"||kind<3)&&!std::binary_search(sol.begin(),sol.end(),plant)))throw std::runtime_error("shuffle oracle mismatch");
            auto ns=[](auto a,auto b){return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();};
            std::cout<<kind<<','<<c<<','<<(1<<18)<<','<<dec(z.blocks)<<','<<dec(z.posts)<<','<<dec(z.leftLoads)<<','<<dec(z.rowLoads)<<','<<dec(z.batches)<<','<<dec(z.singleton)<<','<<dec(z.checks)<<','<<dec(z.hits)<<','<<ns(t0,t1)<<','<<ns(t1,t2)<<'\n';
            continue;
        }
#endif
        join.run(s,w,[&](U u){sol.push_back(u);});auto t1=Clock::now();
        auto expected=oracle(s);auto t2=Clock::now();std::sort(sol.begin(),sol.end());
        if(sol!=expected||((mode=="overlaps"||kind<3)&&!std::binary_search(sol.begin(),sol.end(),plant)))throw std::runtime_error("oracle mismatch");
        auto ns=[](auto a,auto b){return std::chrono::duration_cast<std::chrono::nanoseconds>(b-a).count();};
        std::cout<<k<<','<<res<<','<<kind<<','<<c<<','<<(1<<18)<<','<<dec(w.posts)<<','<<dec(w.words)<<','<<dec(w.updates)<<','<<dec(w.checks)<<','<<dec(w.hits)<<','<<dec(8*w.reads)<<','<<dec(8*w.writes)<<','<<dec(w.scalar)<<','<<dec(4*w.scalarRaw)<<','<<ns(t0,t1)<<','<<ns(t1,t2)<<'\n';
    }
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
