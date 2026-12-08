// Finite-width audit. The chart splitter and eight-state signed-borrow DFA are shared with Waves 2 and 4.
#include "../xsetseed_astra_w4_setjoin/audit_core.hpp"
#include <tuple>
#include <memory>
using V = std::array<long long,3>;

struct Mixer {
    Model width;
    U k1,k2,g;
    U f(U u) const {
        u &= width.m;
        U y = ((u^(u>>width.a))*k1)&width.m;
        return ((y^(y>>width.b))*k2)&width.m;
    }
    U undo(U x) const {
        U y=width.unshift((x*inv(k2))&width.m,width.b);
        return width.unshift((y*inv(k1))&width.m,width.a);
    }
};
struct Label {
    V position{}, phase{};
    Anchor masks{};
    U quotient=0, full=0;
};
long long floor_div(S a,S m) {return (long long)(a>=0 ? a/m : -((-a+m-1)/m));}
struct Primal {
    const Mixer& f;
    int n,k,bits,s1,s2,lead;
    U m,d,d2,w,clear;
    std::array<V,3> dual{},p{};
    std::array<S,3> radius{};
    Borrows dfa;
    U pairs=0,aliases=0,boxes=0,hits=0,literal_tests=0,steps=0;
    Primal(const Mixer& mixer,int cut):f(mixer),n(f.width.n),k(cut),bits(n-k),
        s1(bits-f.width.b),s2(std::max(0,bits-2*f.width.b)),lead(std::max(0,2*f.width.b-bits)),
        m(1ull<<bits),d(mask(k)),d2(mask(k-lead)),
        w(2*mask(n-f.width.a)),clear((m-1)&~(d<<s1)&~(d2<<s2)){
        std::ifstream file("basis.txt");
        int width,cutfile; U word; std::string family;
        while(file>>width>>cutfile>>family>>word){
            for(auto& mat:{&dual,&p}) for(auto& row:*mat) for(auto& v:row) file>>v;
            if(width==n && cutfile==k && word==(f.k1&f.width.m)) break;
        }
        if(!file) throw std::runtime_error("missing exact basis");
        for(int i=0;i<3;++i) radius[i]=S(std::abs(dual[i][0]))*w+
            S(std::abs(dual[i][1]))*d+S(std::abs(dual[i][2]))*d2;
    }
    U top(const V& v,U full) const {
        U z=f.k1*(U(v[0])-full)+(U(v[1])<<s1)+(U(v[2])<<s2);
        if(z&(m-1)) throw std::runtime_error("nonintegral top quotient");
        return (z>>bits)&d;
    }
    Label label(U x,bool high) const {
        U y=f.width.unshift(x*inv(f.k2)&(m-1),f.width.b);
        Label a;
        a.masks.a1=(y>>s1)&d; a.masks.a2=(y>>s2)&d2;
        a.full=inv(f.k1)*(y&clear)-(high?f.g:0);
        U reduced=a.full&(m-1);
        std::array<S,3> pos={S(reduced),0,0};
        for(int j=0;j<3;++j){
            S raw=S(dual[j][0])*reduced;
            long long q=floor_div(raw,m);
            a.phase[j]=(long long)(raw-S(q)*m);
            for(int i=0;i<3;++i) pos[i]-=S(p[i][j])*q;
        }
        for(int i=0;i<3;++i) a.position[i]=(long long)pos[i];
        a.quotient=top(a.position,a.full);
        return a;
    }
    bool literal(const Label& h,const Label& l) const {
        auto corr=[&](const Label& a,U t){
            return inv(f.k1)*((t<<bits)+((t^a.masks.a1)<<s1)+(((t>>lead)^a.masks.a2)<<s2));
        };
        for(U i=0;i<=d;++i) for(U j=0;j<=d;++j){
            U e=(h.full-l.full+corr(h,i)-corr(l,j))&f.width.m;
            if(std::min(e,(-e)&f.width.m)<=w) return true;
        }
        return false;
    }
    bool accepts(const Label& h,const Label& l,int x,int y,U t){
        if(!lead) return dfa.accepts(h.masks,l.masks,x,y,t,k,true,steps);
        int active=1;
        for(int i=0;i<k && active;++i){
            int key=(((h.masks.a1>>i)&1)<<3)|(((l.masks.a1>>i)&1)<<1);
            int out=(((t>>i)&1)<<2)|(((U(x)>>i)&1)<<1);
            if(i<lead){
                int both=dfa.next[1][8*key+out][active]|dfa.next[1][8*key+out+1][active];
                active=(both|(both>>1))&0x55;
            }else{
                int j=i-lead;
                key|=(((h.masks.a2>>j)&1)<<2)|((l.masks.a2>>j)&1);
                out|=(U(y)>>j)&1;
                active=dfa.next[1][8*key+out][active];
            }
            ++steps;
        }
        int signs=(int(x<0)<<1)|int(y<0);
        return active&((1<<signs)|(1<<(signs+4)));
    }
    bool screen(const Label& h,const Label& l){
        ++pairs;
        V lo{},hi{},offset{};
        for(int i=0;i<3;++i){
            S v=S(h.phase[i])-l.phase[i];
            lo[i]=-floor_div(radius[i]+v,m);
            hi[i]=floor_div(radius[i]-v,m);
        }
        bool found=false;
        for(offset[0]=lo[0];offset[0]<=hi[0] && !found;++offset[0])
        for(offset[1]=lo[1];offset[1]<=hi[1] && !found;++offset[1])
        for(offset[2]=lo[2];offset[2]<=hi[2] && !found;++offset[2]){
            ++aliases;
            V shift{},x{};
            for(int i=0;i<3;++i){
                for(int j=0;j<3;++j) shift[i]+=p[i][j]*offset[j];
                x[i]=h.position[i]-l.position[i]+shift[i];
            }
            if(U(std::abs(x[0]))>w || U(std::abs(x[1]))>d || U(std::abs(x[2]))>d2) continue;
            ++boxes;
            U t=(h.quotient-l.quotient+top(shift,0))&d;
            found=accepts(h,l,-x[1],-x[2],t);
        }
        if(literal_tests<16 && ((pairs&63)==1)){
            ++literal_tests;
            if(found!=literal(h,l)) throw std::runtime_error("literal completion mismatch");
        }
        hits+=found;
        return found;
    }
};

int main(int argc,char** argv) try {
    if(argc<5 || argc>7) throw std::runtime_error("audit width mode family span [planted|uniform|zero_all|zero_empty] [k]");
    std::string target=argc>=6?argv[5]:"planted";
    int n=std::stoi(argv[1]), span=std::stoi(argv[4]);
    std::string mode=argv[2],family=argv[3];
    bool denominator=mode=="denominator";
    bool primal=mode=="primal" || denominator, linear=mode=="linear", negative=mode=="negative";
    bool singular=family=="singular",overlap=family=="overlap";
    if(n<12 || n>64 || (!primal && !linear && !negative && mode!="rational") ||
       (!singular && !overlap && family!="regular") ||
       (target!="planted" && target!="uniform" && target!="zero_all" && target!="zero_empty"))
        throw std::runtime_error("unsupported audit parameters");
    int a=(30*n+32)/64,b=(27*n+32)/64;
    int k=primal?std::min(n-2*b,std::max(2,(a+2)/3)):linear?a/2:b/2;
    if(denominator) k=std::max(1,a/4);
    if(argc==7) k=std::stoi(argv[6]);
    if(k<1 || k>=b || span<k || span>=63 || span>n) throw std::runtime_error("bad test span");
    U modulo=1ull<<(n-k),rng=712391+n;
    long long P=negative?-1:3,Q=negative?1:5;
    U k1=linear||primal?K1:(U(P)*inv(Q))^(1ull<<(n-1));
    if(denominator){
        std::ifstream source("basis.txt"); std::string line,kind; int width,cut; U word;
        bool found=false;
        while(std::getline(source,line)){
            std::istringstream fields(line);
            if(fields>>width>>cut>>kind>>word && width==n && cut==k && kind=="denominator"){
                k1=word;found=true;break;
            }
        }
        if(!found) throw std::runtime_error("missing denominator test family");
    }
    U k2=linear?1+(1ull<<(n-1)):K2;
    if (negative) k1=~0ull;
    Mixer f{Model(n),k1,k2,(n%3==0?G<<1:G)};
    if(target.starts_with("zero_")) f.g=0;
    auto chart=[&](U x){return linear?f.width.unshift((x*inv(k2))&mask(n),b):x;};
    auto unchart=[&](U y){return linear?(((y^(y>>b))*k2)&mask(n)):y;};
    auto x=random_matrix(n,rng),y=random_matrix(n,rng);
    if(overlap) y=x;
    Basis original{};
    for(int i=0;i<n;++i) original[i]={
        chart(singular&&i<2?0:x.col[i]),chart(singular&&(i==2||i==3)?0:y.col[i])};
    Split split(n,k,original);
    if(span<split.inner) throw std::runtime_error("span cuts through a chart");
    U plant=randword(rng)&mask(n);
    Pair root={chart(f.f(plant+f.g)),chart(f.f(plant))};
    if(target=="uniform") root={randword(rng)&mask(n),randword(rng)&mask(n)};
    if(target=="zero_empty") root.h^=1;
    root=root^at(split.axes,randword(rng)&mask(span));
    int count=1<<(k-split.shared);
    std::vector<Pair> ls(count),hs(count),shared(1<<split.shared);
    for(int i=0;i<count;++i){ls[i]=at(split.axes,U(i)<<split.shared); hs[i]=at(split.axes,U(i)<<k);}
    for(size_t i=0;i<shared.size();++i) shared[i]=at(split.axes,i);
    std::unique_ptr<Primal> engine;
    if(primal) engine=std::make_unique<Primal>(f,k);
    U passed=0,leaves=0,blocks=1ull<<(span-split.inner),radius=linear?2*mask(n-a):
        2*(std::abs(P)*mask(n-a)+Q*mask(n-b));
    auto key=[&](U word,bool high){
        return ((linear?inv(k1)*word:Q*inv(k2)*word)-(high?(linear?f.g:U(P)*f.g):0))&(modulo-1);
    };
    std::vector<U> hits,oracle;
    for(U j=0;j<blocks;++j){
        Pair base=root^at(split.axes,j<<split.inner);
        auto verify=[&](int i,Pair h){
            ++passed;
            for(auto s:shared){
                ++leaves;Pair point=base^ls[i]^h^s;
                U u=f.undo(unchart(point.l));
                if(f.f(u+f.g)==unchart(point.h)) hits.push_back(u);
            }
        };
        if(primal){
            std::vector<Label> left;
            for(auto l:ls) left.push_back(engine->label(base.l^l.l,false));
            for(auto h:hs){
                auto label=engine->label(base.h^h.h,true);
                for(int i=0;i<count;++i) if(engine->screen(label,left[i])) verify(i,h);
            }
        }else{
            std::vector<std::pair<U,int>> left;
            for(int i=0;i<count;++i) left.emplace_back(key(base.l^ls[i].l,false),i);
            std::sort(left.begin(),left.end());
            for(auto h:hs){
                U v=key(base.h^h.h,true);
                auto range=[&](U low,U high){
                    auto it=std::lower_bound(left.begin(),left.end(),std::pair{low,0});
                    for(;it!=left.end() && it->first<=high;++it) verify(it->second,h);
                };
                U low=(v-radius)&(modulo-1),high=(v+radius)&(modulo-1);
                if(radius>=modulo/2) range(0,modulo-1);
                else if(low<=high) range(low,high);
                else {range(0,high);range(low,modulo-1);}
            }
        }
    }
    U size=1ull<<span;
    if(n==span){
        for(U u=0;u<size;++u){
            U hi=lin(x.inverse,f.f(u+f.g)^unchart(root.h)),lo=lin(y.inverse,f.f(u)^unchart(root.l));
            if(singular ? !(hi&3) && !(lo&12) && !((hi^lo)&~15ull) : hi==lo) oracle.push_back(u);
        }
    }else{
        Pair p=root;
        for(U j=0;j<size;++j){
            U u=(f.undo(unchart(p.h))-f.g)&mask(n);
            if(f.f(u)==unchart(p.l)) oracle.push_back(u);
            if(j+1<size) p=p^split.axes[std::countr_zero(j+1)];
        }
    }
    std::sort(hits.begin(),hits.end());std::sort(oracle.begin(),oracle.end());
    if(hits!=oracle || ((target=="planted" || target=="zero_all") && !std::binary_search(hits.begin(),hits.end(),plant))) throw std::runtime_error("solution mismatch");
    std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"span\":"<<span<<",\"mode\":\""<<mode<<"\",\"graph\":\""<<family<<"\",\"target\":\""<<target
        <<"\",\"K1\":"<<(k1&mask(n))<<",\"K2\":"<<(k2&mask(n))<<",\"G\":"<<(f.g&mask(n))<<",\"shared\":"<<split.shared
        <<",\"pairs_passed\":"<<passed<<",\"leaves\":"<<leaves<<",\"solutions\":"<<hits.size();
    if(primal) std::cout<<",\"pairs\":"<<engine->pairs<<",\"aliases\":"<<engine->aliases<<",\"in_box\":"<<engine->boxes
        <<",\"literal_comparisons\":"<<engine->literal_tests;
    std::cout<<"}\n";
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
