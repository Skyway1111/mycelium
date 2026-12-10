#include "observation.hpp"
#include <fstream>
#include <iostream>
#include <tuple>
#include <string>
#include <immintrin.h>
#include <chrono>
struct Dual{U q,r;};
struct Config{int n,k;U clear;std::array<Dual,3> dual;};
const Config all[]={
#include "lattice.inc"
};
using Key=std::array<U,3>;
struct Grid{
    Key shift{},q{},rad{};
    U m;
    Grid(const Config& cfg):m(mask(cfg.n-cfg.k)){
        for(int i=0;i<3;i++){
            q[i]=cfg.dual[i].q;rad[i]=cfg.dual[i].r;
            shift[i]=std::bit_width(rad[i]); // bin width strictly larger than radius
        }
    }
    Key key(U x) const{
        Key v;for(int i=0;i<3;i++)v[i]=((x*q[i])&m)>>shift[i];return v;
    }
    bool contains(U d)const{
        for(int i=0;i<3;i++){
            U e=q[i]*d&m;
            if(std::min(e,-e&m)>rad[i])return false;
        }
        return true;
    }
    template<class Emit>void bins(U center,Emit emit)const{
        Key near[3]{};int cnt[3]{};
        for(int i=0;i<3;i++){
            U t=center*q[i]&m,lo=(t-rad[i])&m,width=1ull<<shift[i];
            U last=m>>shift[i];
            if(rad[i]>m/2){near[i][0]=0;cnt[i]=1;continue;}
            U nb=std::min(last+1,1+(((lo&(width-1))+2*rad[i])>>shift[i]));
            for(U j=0;j<nb;j++)near[i][cnt[i]++]=((lo>>shift[i])+j)&last;
        }
        for(int i=0;i<cnt[0];i++)for(int j=0;j<cnt[1];j++)for(int k=0;k<cnt[2];k++)
            emit(Key{near[0][i],near[1][j],near[2][k]});
    }
};
struct Carry{
    int p;U lo,keep,s;std::vector<unsigned char> partial,full;
    Carry(const Model& f,U clear):p(std::min({11,f.a,f.n-f.a})),lo(mask(p)),keep(lo&clear),s(std::popcount(keep)),
        partial(1u<<(2*s)),full(1u<<(2*p)){
        // Gap and overlap linkage can only reduce the language; the relaxed DFA is exact at native p=11.
        auto visit=[&](auto&& self,int i,int states,U x,U y)->void{
            if(i==p){
                U l=x*K1&lo,h=y*K1&lo;full[l|(h<<p)]=1;
                partial[_pext_u64(l,keep)|(_pext_u64(h,keep)<<s)]=1;return;
            }
            int g=G>>i&1,h=G>>(i+f.a)&1;int next[4]{};
            for(int st=0;st<4;st++)if(states>>st&1)for(int z=0;z<4;z++){
                int c=st>>1,d=st&1,a=z&1,b=z>>1,v=a^b;
                next[v|((v^g^h^c^d)<<1)]|=1<<(2*((a+g+c)/2)+(b+h+d)/2);
            }
            for(int v=0;v<4;v++)if(next[v])self(self,i+1,next[v],x|U(v&1)<<i,y|U(v>>1)<<i);
        };
        visit(visit,0,3,0,0);
    }
    bool coarse(U l,U h)const{return partial[_pext_u64(l,keep)|(_pext_u64(h,keep)<<s)];}
    bool exact(U l,U h)const{return full[(l&lo)|((h&lo)<<p)];}
};
struct Anchor{U y,top_x,top_w;};
struct Lift{
    const Model& f;int cut;U field;std::vector<U> change;
    Lift(const Model& model,int k,U lo):f(model),cut(f.n-k),field(mask(k)),change(1u<<k){
        for(U i=0;i<change.size();i++)change[i]=f.unshift(i<<cut,f.b)&lo;
    }
    Anchor anchor(U x)const{
        U w=x*I2&f.m;return {f.unshift(w,f.b),x>>cut,w>>cut};
    }
    U low(const Anchor &a,U delta)const{
        U top=(a.top_w+I2*((a.top_x^delta)-a.top_x))&field;
        return a.y^change[top^a.top_w];
    }
};
struct Entry{Key key;Anchor a;U tag;int index;};
int main(int argc,char**argv){
    if(argc<6||argc>7){std::cerr<<"bridge N K ROWS BITS AUDIT [origin-seed-hex]\n";return 2;}
    int n=atoi(argv[1]),k=atoi(argv[2]),bits=atoi(argv[4]);bool audit=atoi(argv[5]);Model f(n);
    int filter=std::getenv("BRIDGE_FILTER")?std::atoi(std::getenv("BRIDGE_FILTER")):2;
    if(filter<0||filter>2||(audit&&filter!=2))throw std::runtime_error("invalid benchmark filter");
    auto c=std::find_if(std::begin(all),std::end(all),[&](const Config&x){return x.n==n&&x.k==k;});
    if(c==std::end(all))throw std::runtime_error("unsupported n,k");
    auto af=read(n,argv[3]);Split chart(n,k,af.axes);Grid grid(*c);Carry carry(f,c->clear);Lift lift(f,k,carry.lo);
    Pair base=af.origin;
    if(argc==7){
        U u=std::stoull(argv[6],nullptr,16);base={f.f(u+G),f.f(u)};
        for(auto r:af.rows)if((std::popcount((base.l&r.l)^(base.h&r.h))&1)!=r.rhs)
            throw std::runtime_error("origin seed outside chart");
    }
    if(bits<chart.inner||bits>n)throw std::runtime_error("invalid slice size");
    Pair start=base;int s=chart.shared,side=1<<(k-s);U blocks=1ull<<(bits-chart.inner);
    std::vector<Pair> left(side),right(side),common(1<<s);
    for(int i=0;i<side;i++){left[i]=at(chart.axes,U(i)<<s);right[i]=at(chart.axes,U(i)<<k);}
    for(int i=0;i<(1<<s);i++)common[i]=at(chart.axes,i);
    std::vector<Entry> table(side);std::vector<U> hits,ref;
    unsigned __int128 total_grid=0,total_coarse=0,total_full=0;U old=0,old_partial=0,old_full=0,warp=0,warp_partial=0,warp_full=0,checks=0;
    auto begin=std::chrono::steady_clock::now();
    for(U b=0;b<blocks;b++){
        for(int i=0;i<side;i++){
            Anchor a=lift.anchor(base.l^left[i].l);U t=(a.y&c->clear)*I1&grid.m;table[i]={grid.key(t),a,t,i};
        }
        std::sort(table.begin(),table.end(),[](auto a,auto b){return a.key<b.key;});
        for(int j=0;j<side;j++){
            Anchor a=lift.anchor(base.h^right[j].h);U center=((a.y&c->clear)*I1-G)&grid.m;
            grid.bins(center,[&](Key key){
                auto it=std::lower_bound(table.begin(),table.end(),key,[](const Entry&e,Key k){return e.key<k;});
                for(;it!=table.end()&&it->key==key;++it){
                    if(!grid.contains(center-it->tag))continue;
                    total_grid+=common.size();
                    if(filter>=1&&!carry.coarse(it->a.y,a.y))continue;
                    total_coarse+=common.size();
                    Pair v=base^left[it->index]^right[j];
                    for(Pair extra:common){
                        U yl=lift.low(it->a,(right[j].l^extra.l)>>lift.cut);
                        U yh=lift.low(a,(left[it->index].h^extra.h)>>lift.cut);
                        if(filter>=2&&!carry.exact(yl,yh))continue;
                        total_full++;
                        Pair x=v^extra;U u=f.u(x.l);if(f.f(u+G)==x.h)hits.push_back(u);
                    }
                }
            });
        }
        if(b+1<blocks)base=base^chart.axes[chart.inner+std::countr_zero(b+1)];
    }
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    if(audit){
        if(bits>29)throw std::runtime_error("audit slice too large");
        base=start;U direct=0,coarse=0,full=0;
        auto radius=[&](U q){unsigned __int128 t=(unsigned __int128)q*2*((1ull<<(n-f.a))-1);
            for(int j=f.b;j<n;j+=f.b){int lo=std::max(0,n-k-j);U v=(q*I1<<lo)&grid.m;
                t+=(unsigned __int128)std::min(v,-v&grid.m)*mask(n-j-lo);}
            return U(std::min<unsigned __int128>(t,(grid.m+1)/2));};
        std::array<U,3> prior={15289,289426,12738};U radii[3];
        for(int i=0;i<3;i++)radii[i]=radius(prior[i]);
        for(U i=0;i<(1ull<<bits);i++){
            U yl=f.y(base.l),yh=f.y(base.h),d=((yh&c->clear)-(yl&c->clear))*I1-G;
            bool p=carry.coarse(yl,yh),v=carry.exact(yl,yh),pass=grid.contains(d);
            direct+=pass;coarse+=pass&&p;full+=pass&&p&&v;
            bool before=true;for(int j=0;j<3;j++){U z=d*prior[j]&grid.m;before&=std::min(z,-z&grid.m)<=radii[j];}
            old+=before;old_partial+=before&&p;old_full+=before&&p&&v;
            if(n==64&&k==5){
                bool wp=true;
                for(int j=0;j<3;j++){
                    U q=prior[j];unsigned rad=unsigned(radii[j]>>27)+3;
                    unsigned th=unsigned(((yh&c->clear)*I1*q)>>27)-unsigned(((q*G)&grid.m)>>27);
                    unsigned tl=unsigned(((yl&c->clear)*I1*q)>>27)>>27;
                    unsigned from=(th-rad)>>27,to=(th+rad)>>27;
                    wp&=((tl-from)&31)<=((to-from)&31);
                }
                warp+=wp;warp_partial+=wp&&p;warp_full+=wp&&v;
            }
            if(bits<n){U u=(f.u(base.h)-G)&f.m;if(f.f(u)==base.l)ref.push_back(u);}
            if(i+1<(1ull<<bits))base=base^chart.axes[std::countr_zero(i+1)];
        }
        if(total_grid!=direct||total_coarse!=coarse||total_full!=full)std::cerr<<U(total_grid)<<"/"<<direct<<" "<<U(total_coarse)<<"/"<<coarse<<" "<<U(total_full)<<"/"<<full<<"\n";
        if(total_grid!=direct||total_coarse!=coarse||total_full!=full)throw std::runtime_error("indexed counts differ from direct");
        if(bits==n){
            U lt[8][256]{},ht[8][256]{},target=0;
            for(int j=0;j<n;j++){auto r=af.rows[j];target|=U(r.rhs)<<j;
                for(int i=0;i<(n+7)/8;i++)for(int v=0;v<256;v++){
                    lt[i][v]|=U(std::popcount((r.l>>(8*i))&U(v))&1)<<j;
                    ht[i][v]|=U(std::popcount((r.h>>(8*i))&U(v))&1)<<j;
                }}
            for(U u=0;u<=f.m;u++){U l=f.f(u),h=f.f(u+G),v=0;
                for(int i=0;i<(n+7)/8;i++)v^=lt[i][l>>(8*i)&255]^ht[i][h>>(8*i)&255];
                if(v==target)ref.push_back(u);}
        }
        std::sort(hits.begin(),hits.end());std::sort(ref.begin(),ref.end());
        if(ref!=hits)throw std::runtime_error("solution set differs from exhaustive oracle");
        checks=U(1)<<bits;
    }
    // Candidate counts can reach 2^64 on a full-domain run.
    auto decimal=[](unsigned __int128 v){std::string s;do{s+=char('0'+v%10);v/=10;}while(v);std::reverse(s.begin(),s.end());return s;};
    std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"bits\":"<<bits<<",\"shared\":"<<s<<",\"anchors\":"<<decimal((unsigned __int128)2*blocks*side)
        <<",\"lattice\":"<<decimal(total_grid)<<",\"partial\":"<<decimal(total_coarse)<<",\"full\":"<<decimal(total_full)
        <<",\"old3\":"<<old<<",\"old3_partial\":"<<old_partial<<",\"old3_full\":"<<old_full
        <<",\"warp\":"<<warp<<",\"warp_partial\":"<<warp_partial<<",\"warp_full\":"<<warp_full<<",\"audited\":"<<checks<<",\"seconds\":"<<seconds<<",\"hits\":[";
    for(size_t i=0;i<hits.size();i++)std::cout<<(i?",\"":"\"")<<std::hex<<hits[i]<<std::dec<<"\"";
    std::cout<<"]}\n";
}
