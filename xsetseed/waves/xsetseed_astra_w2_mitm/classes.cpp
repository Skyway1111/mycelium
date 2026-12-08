#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>
using U=uint64_t;using Big=__uint128_t;
constexpr U G=0x9e3779b97f4a7c15ULL,K1=0xbf58476d1ce4e5b9ULL,K2=0x94d049bb133111ebULL;
U mask(int n){return n==64?~U(0):(U(1)<<n)-1;}
U inv(U k){U v=1;for(int j=0;j<6;j++)v*=2-v*k;return v;}
U unshift(U w,int a,int n){for(int j=a;j<n;j*=2)w^=w>>j;return w;}
std::string dec(Big v){std::string s;do{s+=char('0'+v%10);v/=10;}while(v);std::reverse(s.begin(),s.end());return s;}
struct Item{U repr,weight;};
struct Block{int pos,width;bool active;std::vector<Item> items;};
struct Prefixes{
    int n,k,a,b,p,h;U m,lo;std::vector<U> dirs;std::vector<Block> blocks;std::vector<Big> hist;
    U types=0;
    Prefixes(int width,int cut):n(width),k(cut),a((30*n+32)/64),b((27*n+32)/64),p(std::min(n,k+b)),h(n-p),m(mask(n)),lo(mask(k)),dirs(1<<h),hist((1<<h)+1){
        assert(h<=12);if(!h)return;
        U affected=0;
        for(size_t i=0;i<dirs.size();i++)affected|=dirs[i]=unshift(U(i)<<p,a,n);
        for(int i=0;i<p;){
            bool active=(affected>>i)&1;int end=i+1;while(end<p&&bool((affected>>end)&1)==active)end++;
            int len=end-i;Block bl{i,len,active,{}};U N=U(1)<<len,g=(G>>i)&(N-1);
            if(active){for(U v=0;v<N;v++)bl.items.push_back({v,1});}
            else{
                for(int c=0;c<2;c++){
                    U left=c?0:g,right=c?g:N;
                    for(int t=0;t<=len;t++){
                        U res=mask(t),period=U(1)<<std::min(t+1,len);
                        U first=left+((res-left)&(period-1));
                        if(first<right)bl.items.push_back({(first-g)&(N-1),1+(right-1-first)/period});
                    }
                }
            }
            U total=0;for(auto i:bl.items)total+=i.weight;assert(total==N);
            blocks.push_back(bl);i=end;
        }
    }
    U vh(U u)const{U z=(u+G)&m;return(z^(z>>a))&mask(p);}
    std::vector<std::vector<U>> members(U rep)const{
        std::vector<std::pair<U,U>> keys;for(U d:dirs)keys.emplace_back(vh(rep^d),d);
        std::sort(keys.begin(),keys.end());std::vector<std::vector<U>> out;
        for(size_t i=0;i<keys.size();i++){
            if(i==0||keys[i].first!=keys[i-1].first)out.emplace_back();
            out.back().push_back(keys[i].second);
        }
        return out;
    }
    void census(int i,U rep,Big weight){
        if(!h){hist[1]=Big(1)<<n;types=1;return;}
        if(i<int(blocks.size())){auto& bl=blocks[i];for(auto [v,q]:bl.items)census(i+1,rep|(v<<bl.pos),weight*q);return;}
        types++;
        std::array<U,4096> keys;
        for(size_t j=0;j<dirs.size();j++)keys[j]=vh(rep^dirs[j]);
        std::sort(keys.begin(),keys.begin()+dirs.size());
        for(size_t begin=0;begin<dirs.size();){
            size_t j=begin+1;while(j<dirs.size()&&keys[j]==keys[begin])j++;
            hist[j-begin]+=weight;begin=j;
        }
    }
    U descriptor(U rep)const{
        U key=0;
        for(auto& bl:blocks){
            U N=U(1)<<bl.width, v=(rep>>bl.pos)&(N-1);
            if(bl.active)key=key*N+v;
            else{
                U sum=v+((G>>bl.pos)&(N-1));
                key=key*(2*(bl.width+1))+((sum>>bl.width)*(bl.width+1))+std::min(int(std::countr_one(sum)),bl.width);
            }
        }
        return key;
    }
};
struct System{
    Prefixes& f;std::vector<U> left,right,sol;std::vector<Big> ker;std::array<U,64> piv{};std::array<Big,64> reps{};
    std::array<std::array<U,256>,8> ltab{},rtab{};
    U t,seed,visits=0,passed=0,checked=0;
    System(Prefixes& F,std::vector<U> L,std::vector<U> R,U s):f(F),left(L),right(R),seed(s){
        for(int j=0;j<f.n;j++)for(int i=0;i<256;i++)if((i>>(j%8))&1){ltab[j/8][i]^=L[j];rtab[j/8][i]^=R[j];}
        t=syndrome(seed);int w=f.n-f.k;assert(2*w<=128);
        for(int j=0;j<2*w;j++){
            U v=j<w?L[f.k+j]:R[f.k+j-w];Big h=Big(1)<<j;
            while(v){int i=std::bit_width(v)-1;if(!piv[i]){piv[i]=v;reps[i]=h;break;}v^=piv[i];h^=reps[i];}
            if(!v)ker.push_back(h);
        }
    }
    U mat(const auto& tab,U x)const{U v=0;for(int j=0;j<(f.n+7)/8;j++)v^=tab[j][(x>>(8*j))&255];return v;}
    U mix(U x)const{U y=(x^(x>>f.a))*K1&f.m;return(y^(y>>f.b))*K2&f.m;}
    U undo(U x)const{return unshift(unshift(x*inv(K2)&f.m,f.b,f.n)*inv(K1)&f.m,f.a,f.n);}
    U syndrome(U u)const{return mat(ltab,mix(u))^mat(rtab,mix((u+G)&f.m));}
    void execute(){
        std::map<U,std::vector<std::vector<U>>> cache;
        for(U rep=0;;rep++){
            auto [it,ins]=cache.try_emplace(f.descriptor(rep));if(ins)it->second=f.members(rep);
            for(auto& set:it->second){
                U u=rep^set.front(),wholeL=mix(u),wholeR=mix((u+G)&f.m);
                U l=wholeL&f.lo,r=wholeR&f.lo;
                bool hit=(mat(ltab,wholeL)^mat(rtab,wholeR))==t;
                if(hit)sol.push_back(u);
                U z=t^mat(ltab,l)^mat(rtab,r);Big tuple=0;visits++;
                while(z){int i=std::bit_width(z)-1;if(!piv[i])break;z^=piv[i];tuple^=reps[i];}
                if(z)continue;
                passed++;
                if(ker.size()>=63||set.size()-1<=(U(1)<<ker.size())){
                    for(size_t ci=1;ci<set.size();ci++){U cand=rep^set[ci];checked++;if(syndrome(cand)==t)sol.push_back(cand);}
                }else{
                    for(U j=0;j<(U(1)<<ker.size());j++){
                        Big h=tuple;
                        for(size_t i=0;i<ker.size();i++)if(j>>i&1)h^=ker[i];
                        int w=f.n-f.k;
                        U x=l|((h&mask(w))<<f.k),y=r|((h>>w)<<f.k);
                        if(x==wholeL)continue;U s=undo(x);checked++;
                        if(std::binary_search(set.begin(),set.end(),s^rep)&&mix((s+G)&f.m)==y)sol.push_back(s);
                    }
                }
            }
            if(rep==mask(f.p))break;
        }
    }
};
int main(int argc,char**argv){
    if(argc==3){
        Prefixes f(std::stoi(argv[1]),std::stoi(argv[2]));f.census(0,0,1);
        Big sum=0;std::cout<<"{\"n\":"<<f.n<<",\"k\":"<<f.k<<",\"p\":"<<f.p<<",\"hist\":[";
        for(size_t i=0;i<f.hist.size();i++){std::cout<<(i?",":"")<<dec(f.hist[i]);sum+=i*f.hist[i];}
        assert(sum==(Big(1)<<f.n));std::cout<<"],\"types\":"<<f.types<<"}\n";
    }else{
        int n,k;U seed;
        while(std::cin>>n>>k>>seed){
            std::vector<U>L(n),R(n);for(U &v:L)std::cin>>v;for(U &v:R)std::cin>>v;
            Prefixes f(n,k);System sys(f,L,R,seed);
            if(argc==2&&std::string(argv[1])=="--solve"){sys.t=seed;sys.execute();for(U hit:sys.sol)std::cout<<hit<<"\n";continue;}
            assert(n<64);auto start=std::chrono::steady_clock::now();sys.execute();
            auto middle=std::chrono::steady_clock::now();std::vector<U> direct;
            for(U u=0;u<=f.m;u++)if(sys.syndrome(u)==sys.t)direct.push_back(u);
            auto end=std::chrono::steady_clock::now();std::sort(sys.sol.begin(),sys.sol.end());assert(direct==sys.sol);
            std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"seed\":"<<seed<<",\"t\":"<<sys.t<<",\"delta\":"<<sys.ker.size()<<",\"groups\":"<<sys.visits<<",\"pass\":"<<sys.passed<<",\"checks\":"<<sys.checked<<",\"solutions\":[";
            for(size_t j=0;j<direct.size();j++)std::cout<<(j?",":"")<<direct[j];
            std::cout<<"],\"class_seconds\":"<<std::chrono::duration<double>(middle-start).count()<<",\"direct_seconds\":"<<std::chrono::duration<double>(end-middle).count()<<"}\n";
        }
    }
}
