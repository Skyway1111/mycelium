// Exact existence of an additive differential through right-xorshift. Join two such supports on delta.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <string>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>
using U=uint64_t;
constexpr U G=0x9E3779B97F4A7C15ULL,K=0xBF58476D1CE4E5B9ULL;
struct Trans {int old,next[8],n,raws[8];};
unsigned allow[2][4][8][8]{};
std::vector<Trans> table[4][8][8];
void init(){
    for(int k:{2,3}){
        int m=(1<<k)-1;
        for(int a=0;a<2;a++)for(int test=0;test<=m;test++)for(int val=0;val<=m;val++)for(int u=0;u<=m;u++)
            if((((a?u^(u>>1):u)^val)&test)==0)allow[a][k][test][val]|=1<<u;
        for(int g=0;g<=m;g++)for(int d=0;d<=m;d++)for(int cg=0;cg<=m;cg++){
            int diff=g^cg,cv=diff^(diff>>1)^d;
            Trans t{cg|(cv<<3),{},0};
            for(int u=0;u<=m;u++){
                int v=u^(u>>1),ng=(u&g)|((u^g)&cg),nd=(v&d)|((v^d)&cv),idx=ng|(nd<<3);
                int z=std::find(t.next,t.next+t.n,idx)-t.next;
                if(z==t.n)t.next[t.n++]=idx;
                t.raws[z]|=1<<u;
            }
            table[k][g][d].push_back(t);
        }
    }
}
int column(U v,int j,int a,int k){return ((v>>j)&1)|(((v>>(j+a))&1)<<1)|(k==3?(((v>>(j+2*a))&1)<<2):0);}
bool possible(int n,int a,U offset,U delta,U known=0,U val=0,int shifted=0){
    int r=n-2*a;
    assert(r>=0 && r<=a);
    std::array<uint16_t,64> states{},next{};
    for(int e=0;e<16;e++){
        int cg=(e&3)<<1,cd=((e>>2)&3)<<1;
        if(!r){cg&=3;cd&=3;}
        states[cg|(cd<<3)]|=1<<e;
    }
    for(int j=0;j<a;j++){
        int k=j<r?3:2;
        next.fill(0);bool alive=false;
        auto& tr=table[k][column(offset,j,a,k)][column(delta,j,a,k)];
        unsigned filter=allow[shifted][k][column(known,j,a,k)][column(val,j,a,k)];
        for(auto& t:tr)if(auto labels=states[t.old]){
            alive=true;
            for(int z=0;z<t.n;z++){
                if(!(filter&t.raws[z]))continue;
                int v=t.next[z];if(j+1==r)v&=27;
                next[v]|=labels;
            }
        }
        if(!alive)return false;
        states=next;
    }
    for(int e=0;e<16;e++)if(states[(e&3)|((e>>2)<<3)]&(1<<e))return true;
    return false;
}
void small(int n){
    int a=(30*n+32)/64,b=(27*n+32)/64,size=1<<n,m=size-1;
    std::vector<bool> support(size),real(size),relax(size);
    auto A=[](int u,int a){return u^(u>>a);};
    for(int u=0;u<size;u++){
        int v=A(u,a),h=A((u+G)&m,a),d=(h-v)&m;
        support[d]=true;
        real[(A((h*K)&m,b)-A((v*K)&m,b))&m]=true;
    }
    for(int d=0;d<size;d++){
        assert(possible(n,a,G&m,d)==support[d]);
        if(!support[d])continue;
        int ydiff=(d*K)&m;
        for(int y=0;y<size;y++)relax[(A((y+ydiff)&m,b)-A(y,b))&m]=true;
    }
    std::cout<<"{\"n\":"<<n<<",\"joined\":"<<std::count(relax.begin(),relax.end(),true)<<",\"exact\":"<<std::count(real.begin(),real.end(),true)<<"}\n";
}
U inverse=1;
bool joinprefix(U D,U R,int target,int p,U y,int& budget,int& nodes,U& witness){
    if(p==target){witness=y;return true;}
    if(budget<=0)return false;
    U mask=(p==63)?~U(0):(U(1)<<(p+1))-1;
    for(int bit=0;bit<=1 && budget>0;bit++){
        U candidate=y|(U(bit)<<p);budget--;nodes++;
        if(possible(64,30,G,D,mask,inverse*candidate,1) && possible(64,27,D*K,R,mask,candidate)
            && joinprefix(D,R,target,p+1,candidate,budget,nodes,witness))return true;
    }
    return false;
}
U undo(U v,int a){
    for(int j=a;j<64;j*=2)v^=v>>j;
    return v;
}
U wordmask(int n){return n==64?~U(0):(U(1)<<n)-1;}
struct Word{
    int n,a,b;U mask;
    explicit Word(int bits):n(bits),a((30*n+32)/64),b((27*n+32)/64),mask(wordmask(n)){}
    U mix(U x)const{U y=((x^(x>>a))*K)&mask;return ((y^(y>>b))*0x94D049BB133111EBULL)&mask;}
};
void allseeds(const Word& f,U D,U R,int p,U y,U& budget,U& nodes,std::vector<U>& answers){
    if(p==f.n){
        U u=undo((inverse*y)&f.mask,f.a),h=(u+G)&f.mask,yh=K*(h^(h>>f.a))&f.mask;
        assert(((yh-y)&f.mask)==((K*D)&f.mask) && (((yh^(yh>>f.b))-(y^(y>>f.b)))&f.mask)==R);
        answers.push_back(u);return;
    }
    U mask=wordmask(p+1);
    for(int bit=0;bit<=1 && budget;bit++){
        U v=y|(U(bit)<<p);budget--;nodes++;
        if(possible(f.n,f.a,G,D,mask,inverse*v,1) && possible(f.n,f.b,D*K,R,mask,v))
            allseeds(f,D,R,p+1,v,budget,nodes,answers);
    }
}
struct Axes{
    Word f;U len,base,span,bd2;
    std::vector<std::pair<U,U>> table;
    explicit Axes(int n):f(n){
        U bd1=2*wordmask(n-f.a);bd2=2*wordmask(n-f.b);
        base=((G&f.mask)-bd1)&f.mask;span=2*bd1;
        len=U(1)<<std::min(21,(int(std::bit_width(span))+1)/2+2);
        table.reserve(len);
        for(U j=0;j<len;j++)table.emplace_back((K*j)&f.mask,j);
        std::sort(table.begin(),table.end());
    }
    std::vector<U> candidates(U R,int& all,int& first){
        std::vector<U> ds;
        for(U start=0;start<=span;start+=len){
            U off=K*(base+start),lo=(R-off-bd2)&f.mask,hi=(R-off+bd2)&f.mask;
            auto visit=[&](U l,U h){
                auto it=std::lower_bound(table.begin(),table.end(),std::pair<U,U>{l,0});
                for(;it!=table.end() && it->first<=h;it++){
                    U j=start+it->second;if(j>span)continue;
                    U D=(base+j)&f.mask;all++;
                    if(!possible(f.n,f.a,G,D))continue;
                    first++;
                    if(possible(f.n,f.b,K*D,R))ds.push_back(D);
                }
            };
            if(lo<=hi)visit(lo,hi);else{visit(lo,f.mask);visit(0,hi);}
        }
        return ds;
    }
};
void xor_solver(int n,int argc,char**argv){
    auto begin=std::chrono::steady_clock::now();Axes axes(n);Word f(n);
    auto now=[](){return std::chrono::steady_clock::now();};
    double setup=std::chrono::duration<double>(now()-begin).count();
    U k2=0x94D049BB133111EBULL,inv2=1;
    for(int i=0;i<6;i++)inv2*=2-k2*inv2;
    int arg=3;
    for(;;){
        U beta;
        if(arg<argc)beta=std::stoull(argv[arg++],nullptr,0);
        else if(argc>3 || !(std::cin>>beta))break;
        U active=beta&(f.mask>>1);
        U sub=active,nodes=0,raw=0,kept=0,diffs=0;std::vector<U> answers;
        auto start=now();
        do{
            U R=((beta-2*sub)*inv2)&f.mask;int all=0,first=0;
            auto ds=axes.candidates(R,all,first);raw+=all;kept+=ds.size();diffs++;
            for(U D:ds){
                U budget=~U(0);std::vector<U> candidates;
                allseeds(f,D,R,0,0,budget,nodes,candidates);assert(budget);
                for(U u:candidates)if((f.mix(u)^f.mix((u+G)&f.mask))==beta)answers.push_back(u);
            }
            if(!sub)break;
            sub=(sub-1)&active;
        }while(true);
        std::sort(answers.begin(),answers.end());assert(std::adjacent_find(answers.begin(),answers.end())==answers.end());
        auto end=now();double brute_s=0;
        if(n<=32 && argc>3){
            auto st=now();std::vector<U> ref;
            for(U u=0;u<=f.mask;u++)if((f.mix(u)^f.mix((u+G)&f.mask))==beta)ref.push_back(u);
            brute_s=std::chrono::duration<double>(now()-st).count();assert(ref==answers);
        }
        std::cout<<"{\"n\":"<<n<<",\"beta\":"<<beta<<",\"R_count\":"<<diffs<<",\"interval_axes\":"<<raw
                 <<",\"joined_axes\":"<<kept<<",\"nodes\":"<<nodes<<",\"setup_s\":"<<setup<<",\"query_s\":"
                 <<std::chrono::duration<double>(end-start).count()<<",\"brute_s\":"<<brute_s<<",\"u\":[";
        for(size_t i=0;i<answers.size();i++)std::cout<<(i?",":"")<<answers[i];std::cout<<"]}\n";
    }
}
void count_mask(const Word& f,U D,U beta,U sub,int p,U y,U& budget,U& nodes,U& freq){
    if(p==f.n){freq++;return;}
    U bit=U(1)<<p,mask=wordmask(p+1);
    for(int v=0;v<2 && budget;v++){
        U z=y|(v?bit:0);if((beta&(z^sub)&bit)!=0)continue;
        budget--;nodes++;
        if(possible(f.n,f.a,G,D,mask,inverse*z,1))count_mask(f,D,beta,sub,p+1,z,budget,nodes,freq);
    }
}
void first_mask(int n,U beta,U budget){
    Word f(n);U active=beta&(f.mask>>1),left=0;
    int take=std::min(20,std::popcount(active)/2);
    U rem=active;
    for(int i=0;i<take;i++){U b=rem&-rem;left|=b;rem^=b;}
    std::vector<std::pair<U,U>> list;list.reserve(U(1)<<take);
    for(U sub=left;;sub=(sub-1)&left){
        list.emplace_back((-2*inverse*sub)&f.mask,sub);if(!sub)break;
    }
    std::sort(list.begin(),list.end());
    U g=G&f.mask,bd=2*wordmask(n-f.a),freq=0,nodes=0,matches=0;
    for(U sub=rem;;sub=(sub-1)&rem){
        U base=inverse*(beta-2*sub),lo=(g-bd-base)&f.mask,hi=(g+bd-base)&f.mask;
        auto visit=[&](U l,U h){
            auto it=std::lower_bound(list.begin(),list.end(),std::pair<U,U>{l,0});
            for(;it!=list.end() && it->first<=h && budget;it++){
                U D=(base+it->first)&f.mask;
                if(possible(n,f.a,G,D)){matches++;count_mask(f,D,active,sub|it->second,0,0,budget,nodes,freq);}
            }
        };
        if(lo<=hi)visit(lo,hi);else{visit(lo,f.mask);visit(0,hi);}
        if(!sub || !budget)break;
    }
    std::cout<<"{\"n\":"<<n<<",\"beta\":"<<beta<<",\"nodes\":"<<nodes<<",\"axes\":"<<matches
             <<",\"freq\":"<<freq<<",\"complete\":"<<(budget?"true":"false")<<"}\n";
}
void exact_join(int n){
    Word f(n);U size=f.mask+1,bd=2*wordmask(n-f.b);
    std::vector<bool> known(size);std::vector<int64_t> centers;
    for(U u=0;u<size;u++){
        U h=(u+G)&f.mask,D=((h^(h>>f.a))-(u^(u>>f.a)))&f.mask,dy=(K*D)&f.mask;
        if(known[dy])continue;
        known[dy]=true;
        for(int i=-1;i<=1;i++)centers.push_back(int64_t(dy)+i*int64_t(size));
    }
    std::sort(centers.begin(),centers.end());size_t left=0,right=0;U hits=0,probes=0;
    for(int64_t R=0;R<int64_t(size);R++){
        while(left<centers.size() && centers[left]<R-int64_t(bd))left++;
        while(right<centers.size() && centers[right]<=R+int64_t(bd))right++;
        size_t len=right-left;
        for(size_t j=0;j<len;j++){
            auto d=centers[left+(j+len/2)%len];probes++;
            if(possible(n,f.b,d&f.mask,R)){hits++;break;}
        }
    }
    std::cout<<"{\"n\":"<<n<<",\"joined\":"<<hits<<",\"probes\":"<<probes<<"}\n";
}
int main(int argc,char**argv){
    if(argc<2){std::cerr<<"Usage: coupled xor WORD_BITS [XOR_MASK ...], or see REPORT.md for experiments.\n";return 2;}
    init();for(int i=0;i<6;i++)inverse*=2-K*inverse;if(std::string(argv[1])=="joined"){exact_join(std::atoi(argv[2]));return 0;}
    if(std::string(argv[1])=="first"){U beta;while(std::cin>>beta)first_mask(std::atoi(argv[2]),beta,std::strtoull(argv[3],nullptr,10));return 0;}
    if(std::string(argv[1])=="xor"){xor_solver(std::atoi(argv[2]),argc,argv);return 0;}
    int n=std::atoi(argv[1]);
    if(n!=64){small(n);return 0;}
    Axes axes(n);Word f(n);
    std::mt19937_64 rng(42062021);
    for(int trial=0;trial<std::atoi(argv[2]);trial++){
        U R=rng();
        bool plant=argc>3 && std::string(argv[3])=="all";
        bool exhaustive=plant || (argc>3 && std::string(argv[3])=="rawall");
        U planted=0;
        if(plant){
            planted=R;U h=planted+G,y=K*(planted^(planted>>30)),yh=K*(h^(h>>30));
            R=(yh^(yh>>27))-(y^(y>>27));
        }
        int all=0,d1ok=0;auto ds=axes.candidates(R,all,d1ok);int joined=ds.size();
        if(exhaustive){
            U budget=std::strtoull(argv[4],nullptr,10),nodes=0;int tried=0;std::vector<U> ans;
            for(U D:ds){
                if(!budget)break;
                tried++;allseeds(f,D,R,0,0,budget,nodes,ans);
            }
            if(budget && plant)assert(std::find(ans.begin(),ans.end(),planted)!=ans.end());
            std::cout<<"{\"R\":"<<R<<",\"planted\":"<<planted<<",\"complete\":"<<(budget?"true":"false")
                     <<",\"nodes\":"<<nodes<<",\"axes_tried\":"<<tried<<",\"axes_total\":"<<ds.size()<<",\"seeds\":[";
            for(size_t i=0;i<ans.size();i++)std::cout<<(i?",":"")<<ans[i];std::cout<<"]}\n";continue;
        }
        if(argc>3){
            int depth=std::atoi(argv[3]),limit=std::atoi(argv[4]),nodes=0,tried=0;
            U tag=0,goodD=0;bool found=false;
            for(U D:ds){
                ++tried;
                if(joinprefix(D,R,depth,0,0,limit,nodes,tag)){goodD=D;found=true;break;}
                if(limit==0)break;
            }
            std::cout<<"{\"R\":"<<R<<",\"depth\":"<<depth<<",\"found\":"<<(found?"true":"false")
                     <<",\"nodes\":"<<nodes<<",\"D_axes_tried\":"<<tried<<",\"D\":"<<goodD<<",\"tag\":"<<tag<<"}\n";continue;
        }
        std::cout<<"{\"n\":64,\"R\":"<<R<<",\"interval\":"<<all<<",\"first\":"<<d1ok<<",\"joined\":"<<joined<<"}\n";
    }
}
