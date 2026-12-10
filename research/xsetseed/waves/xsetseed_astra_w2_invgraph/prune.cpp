#include "common.hpp"
#include <chrono>
#include <fstream>
#include <string>
struct Bdd {
    std::vector<std::array<int,3>> nodes;
    bool accept(U d)const{int i=nodes.size()-1;while(i>1){auto row=nodes[i];i=row[1+((d>>row[0])&1)];}return i;}
    Bdd(){std::ifstream f("bdd.txt");int b,l,h;while(f>>b>>l>>h)nodes.push_back({b,l,h});if(nodes.size()!=796)throw std::runtime_error("BDD import");}
};
int main(int argc,char**argv){
    if(argc!=5)return 2;
    int n=atoi(argv[1]),k=atoi(argv[2]),p=atoi(argv[3]);U seed=strtoull(argv[4],0,0);
    if(k<1||k>8||p>=63||p>n||2*k>p)return 2;
    Model f(n);auto b=random_matrix(n,seed);Geometry g(n,k,b);Phase phase(n,k);Bdd bdd;
    U planted=randword(seed)&f.m;Pair origin{f.f(planted+G),f.f(planted)};
    U target=origin.l^lin(b.col,origin.h);
    int hcount=1<<k,lcount=1<<(g.rectangle_bits-k);
    std::vector<Pair> hp(hcount),lq(lcount);
    for(int i=0;i<hcount;i++)hp[i]=at(g.v,i);
    for(int j=0;j<lcount;j++)lq[j]=at(g.v,U(j)<<k);
    U blocks=1ull<<(p-g.rectangle_bits),rect_reject=0,strip_reject=0,visits=0,after_range=0,after_bdd=0;
    std::vector<U> hits,reference;
    U bound=2*((1ull<<(n-f.a))-1);int shift=n-k-6;
    auto tick=[](){return std::chrono::steady_clock::now();};auto t0=tick();
    Pair base=origin;std::vector<U> tags(hcount),ranges(lcount);
    for(U outer=0;outer<blocks;outer++){
        U lset=0,hset=0;for(int i=0;i<hcount;i++){
            tags[i]=phase.tag(f,base.l^hp[i].l);
            lset|=1ull<<(tags[i]>>shift);
        }
        for(int j=0;j<lcount;j++){
            U center=(phase.tag(f,base.h^lq[j].h)-phase.q*G)&phase.m;
            U span=64;
            if(phase.rad<=phase.m/2)span=1+((((center-phase.rad)&mask(shift))+2*phase.rad)>>shift);
            U bins=span>=64?~0ull:std::rotl(mask(span),int(((center-phase.rad)&phase.m)>>shift));
            ranges[j]=bins;hset|=bins;
        }
        if(!(hset&lset)){rect_reject++;strip_reject+=lcount;}
        else for(int j=0;j<lcount;j++){
            if(!(ranges[j]&lset)){strip_reject++;continue;}
            // Every surviving strip is explicitly split. A binary trie of bin unions could refine it further.
            for(int i=0;i<hcount;i++)if(ranges[j]>>(tags[i]>>shift)&1){
                Pair v=base^hp[i]^lq[j];visits++;
                U yh=f.y(v.h),yl=f.y(v.l),d=I1*(yh-yl)&f.m;
                if(((d-(G-bound))&f.m)>2*bound)continue;
                after_range++;
                if(n==64&&!bdd.accept(d))continue;
                after_bdd++;
                U u=f.unshift(yl*I1&f.m,f.a);
                if(f.f(u+G)==v.h)hits.push_back(u);
            }
        }
        if(outer+1<blocks)base=base^g.v[g.rectangle_bits+std::countr_zero(outer+1)];
    }
    double sec=std::chrono::duration<double>(tick()-t0).count();
    t0=tick();
    if(p==n){ // Independent forward enumeration, including matrix application by bytes.
        U lut[8][256]={};for(int j=0;j<(n+7)/8;j++)for(int i=1;i<256;i++)lut[j][i]=lut[j][i&(i-1)]^b.col[8*j+std::countr_zero(unsigned(i))];
        for(U u=0;u<=f.m;u++){U h=f.f(u+G),l=f.f(u)^target;for(int j=0;j<(n+7)/8;j++)l^=lut[j][(h>>(8*j))&255];if(!l)reference.push_back(u);}
    }else{
        Pair v=origin;for(U i=0;i<(1ull<<p);i++){
            U u=f.u(v.h)-G;if(f.f(u)==v.l)reference.push_back(u&f.m);
            if(i+1<(1ull<<p))v=v^g.v[std::countr_zero(i+1)];
        }
    }
    double refsec=std::chrono::duration<double>(tick()-t0).count();
    std::sort(hits.begin(),hits.end());std::sort(reference.begin(),reference.end());
    if(hits!=reference||!std::binary_search(hits.begin(),hits.end(),planted))throw std::runtime_error("exactness");
    printf("{\"seed\":%s,\"n\":%d,\"k\":%d,\"p\":%d,\"q\":%llu,\"radius\":%llu,\"blocks\":%llu,\"rect_reject\":%llu,\"strips\":%llu,\"strip_reject\":%llu,\"leaves\":%llu,\"range\":%llu,\"support\":%llu,\"hits\":%zu,\"prune_s\":%.9g,\"ref_s\":%.9g}\n",argv[4],n,k,p,phase.q,phase.rad,blocks,rect_reject,blocks*lcount,strip_reject,visits,after_range,after_bdd,hits.size(),sec,refsec);
}
