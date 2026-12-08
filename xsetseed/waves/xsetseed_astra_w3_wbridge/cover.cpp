#include "mix.hpp"
#include <immintrin.h>
#include <unordered_set>
struct Witness{U word,raw,gap_lo,gap_hi;};
int main(int argc,char**argv){
    if(argc!=5){std::cerr<<"cover N FREE_HEX BASE_HEX count|emit|audit\n";return 2;}
    int n=std::stoi(argv[1]);if(n<12||n>64)return 2;
    Mix f(n);U free=std::stoull(argv[2],nullptr,16)&f.m,base=std::stoull(argv[3],nullptr,16)&~free&f.m;
    std::string mode=argv[4];if(mode!="count"&&mode!="emit"&&mode!="audit")return 2;
    bool audit=mode=="audit";if(audit&&std::popcount(free)>28)return 2;
    auto cut=[&](int p){U s=0;for(int j=0;j<f.b;j++)for(int i=j;i<n;i+=f.b)if(p-->0)s|=U(1)<<i;return s;};
    int pl=n/2;U L=cut(pl),H=cut(n-pl);int k=0;
    for(;k<n;k++){U chain=0;for(int i=k;i<n;i+=f.b)chain|=U(1)<<i;if(chain&~(L&H))break;}
    U bottom=mask(k);int gap=f.a-k;U gm=mask(gap),gap_free=(free>>k)&gm,gap_base=(base>>k)&gm;
    U top=free&~mask(f.a+k),topN=U(1)<<std::popcount(top);
    auto field=[&](int shift){std::vector<U> values;U s=free>>shift&bottom,b=base>>shift&bottom;
        for(U i=0;i<(U(1)<<std::popcount(s));i++)values.push_back(b|_pdep_u64(i,s));
        return values;};
    auto xs=field(0),ys=field(f.a);U ng=U(1)<<std::popcount(gap_free);
    std::vector<Witness> list;
    for(U x:xs){
        U z=x+(G&bottom),threshold=(gm+1)-((G>>k&gm)+(z>>k));
        U lo=0,hi=ng;while(lo<hi){U mid=(lo+hi)/2;if((_pdep_u64(mid,gap_free)|gap_base)<threshold)lo=mid+1;else hi=mid;}
        for(U y:ys)for(int d=0;d<2;d++){
            U start=d?lo:0,stop=d?ng:lo;if(start==stop)continue;
            U vl=x^y,vh=(z^(y+(G>>f.a)+d))&bottom;
            U key=(vl*K1&bottom)|((vh*K1&bottom)<<k);
            list.push_back({key,x|(y<<f.a)|(base&~mask(f.a+k)),start,stop});
        }
    }
    std::sort(list.begin(),list.end(),[](auto x,auto y){return x.word<y.word;});
    std::vector<U> bitmap;if(audit&&n<=28)bitmap.resize(((U(1)<<n)+63)/64);
    std::unordered_set<U> seen;U unique=0;unsigned __int128 visits=0,all=0;
    auto packed=[&](U x,U y){return _pext_u64(x,L)|(_pext_u64(y,H)<<pl);};
    auto save=[&](U z){if(!audit){std::cout<<std::hex<<z<<'\n';return;}
        if(bitmap.empty()){unique+=seen.insert(z).second;return;}
        U flag=U(1)<<(z&63);unique+=!(bitmap[z>>6]&flag);bitmap[z>>6]|=flag;};
    auto physical=[&](U u){return packed(f.w(u),f.w(u+G));};
    U cap=U(1)<<(n-2*k),dense=0,sparse=0;
    for(size_t i=0;i<list.size();){
        size_t j=i;U mass=0;
        while(j<list.size()&&list[j].word==list[i].word){mass+=(list[j].gap_hi-list[j].gap_lo)*topN;j++;}
        visits+=std::min(mass,cap);all+=mass;dense+=mass>=cap;sparse+=mass<cap;
        if(mode!="count"){
            if(mass<cap){
                for(size_t t=i;t<j;t++)for(U g=list[t].gap_lo;g<list[t].gap_hi;g++){
                    U raw=list[t].raw|((_pdep_u64(g,gap_free)|gap_base)<<k);
                    for(U h=0;h<topN;h++)save(physical(raw|_pdep_u64(h,top)));
                }
            }else{
                U low=list[i].word&bottom;U high=list[i].word>>k;
                for(U t=0;t<cap;t++){
                    U wl=_pdep_u64(t,L&~bottom),wh=_pdep_u64(t>>(pl-k),H&~bottom);
                    wl|=(low^undo(wl,f.b))&bottom;wh|=(high^undo(wh,f.b))&bottom;
                    save(packed(wl,wh));
                }
            }
        }
        i=j;
    }
    if(all!=((unsigned __int128)1<<std::popcount(free)))throw std::runtime_error("fiber masses do not partition input");
    if(audit)for(U i=0;i<(U(1)<<std::popcount(free));i++){
        U z=physical(base|_pdep_u64(i,free));
        if(bitmap.empty()?!seen.count(z):!(bitmap[z>>6]>>(z&63)&1))throw std::runtime_error("missed physical word");
    }
    if(mode!="emit")std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"dense\":"<<dense<<",\"sparse\":"<<sparse
        <<",\"emissions\":"<<U(visits)<<",\"unique_audited\":"<<unique<<"}\n";
}
