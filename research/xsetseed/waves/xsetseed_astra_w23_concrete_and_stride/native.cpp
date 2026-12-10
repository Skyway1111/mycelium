#include "../../gpu/matrix.hpp"
#include "displacement.hpp"
#include <chrono>
#include <memory>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

using Wide=unsigned __int128;
using Signed=__int128;
using Clock=std::chrono::steady_clock;
constexpr U W=2*((1ull<<34)-1);
std::string dec(Wide n){
    std::string s;do{s.push_back(char('0'+n%10));n/=10;}while(n);
    return {s.rbegin(),s.rend()};
}
struct Center {U value; int x,y;};
struct Projection {U low,width;};
struct Record {U base; unsigned a1,a2,profile;};
struct Stats {
    Wide delta_reads=0, delta_queries=0, equality_tests=0;
    Wide blocks=0,posts=0,left_posts=0,probes=0,entries=0,three=0,wrapped=0,stride=0,queries=0,
         offsets=0,center_reads=0,inside=0,dp=0,ideal=0,checks=0,output=0,axis_calls=0;
};
struct Dual {U q,r,bins;unsigned shift;};
struct Carries {
    unsigned char next[2][128][256]{};
    Carries(){
        for(unsigned full=0;full<2;full++)for(unsigned key=0;key<128;key++){
            const unsigned flags=key>>3, word=key&7;
            auto &row=next[full][key];
            for(unsigned c=0;c<8;c++)for(unsigned h=0;h<2;h++)for(unsigned l=0;l<2;l++){
                unsigned vr=(7*h)^((flags>>2)&3),vl=(7*l)^(flags&3);
                unsigned use=full?7:6;
                if(((vr^vl^c^word)&use)!=0)continue;
                unsigned b=((~vr&(vl|c))|(vl&c))&use;
                row[1<<c]|=1u<<b;
            }
            for(unsigned m=1;m<256;m++)row[m]=row[m&(m-1)]|row[m&-m];
        }
    }
    bool accepts(Record h,Record l,int x,int y,U top,int k,int skip,Stats& st)const{
        unsigned states=1;
        for(int j=0;j<k&&states;j++){
            unsigned gh=(h.a1>>j&1)*2,gl=(l.a1>>j&1)*2,low=0;
            if(j>=skip){gh|=h.a2>>(j-skip)&1;gl|=l.a2>>(j-skip)&1;low=U(y)>>(j-skip)&1;}
            unsigned word=((top>>j&1)*4)|((U(x)>>j&1)*2)|low;
            states=next[j>=skip][((4*gh+gl)<<3)|word][states];++st.dp;
        }
        int b=2*(x<0)+(y<0);return states&((1<<b)|(1<<(b+4)));
    }
};
struct Index {
    int k,p,skip,s1,s2; U mm,m,d,d2,c1,c2,keep,visible; unsigned bucketBits;
    std::vector<U> qs;
    std::vector<unsigned> live;
    unsigned firstLive=0;
    std::array<Dual,3> axes{};
    std::vector<Projection> env;
    std::vector<Center> centers;
    std::vector<std::uint32_t> offsets;
    std::array<unsigned,16> allow{};
    Carries carry;
    std::unique_ptr<Displacements> physical;
    Index(int kk,unsigned prefixBits,const std::string& path):k(kk),p(64-k),skip(std::max(0,k-10)),s1(p-27),s2(std::max(0,p-54)),
        mm(mask(p)),m(mm+1),d(mask(k)),d2(mask(k-skip)),c1(I1<<s1),c2(I1<<s2),
        keep(mm&~(d<<s1)&~(d2<<s2)),visible(mask(s2)),bucketBits(prefixBits){
        if(k<6||k>14||prefixBits>28)throw std::runtime_error("cut or prefix outside supported range");
        std::ifstream in(path);
        for(std::string line;std::getline(in,line);){
            std::istringstream row(line);int w;U q;
            if(row>>w&&w==k)while(row>>q)qs.push_back(q);
        }
        if(qs.size()<3)throw std::runtime_error("missing cut palette");
        auto lift=[&](U x)->Signed{x&=mm;return x>mm/2?Signed(x)-m:Signed(x);};
        for(unsigned t=0;t<3;t++){
            U q=qs[t];Signed a=lift(q*c1),b=lift(q*c2);
            Signed r=Signed(q)*W+(a<0?-a:a)*d+(b<0?-b:b)*d2;
            U radius=U(std::min<Signed>(r,m));unsigned shift=std::bit_width(radius-1);
            axes[t]={q,radius,1ull<<(p-shift),shift};
        }
        for(unsigned t=0;t<qs.size();t++){
            const U q=qs[t];Signed u=lift(q*c1),v=lift(q*c2),width=0;
            for(int j=0;j<k;j++){
                Signed a=u*(Signed(1)<<j),b=j>=skip?v*(Signed(1)<<(j-skip)):0;
                auto mag=[&](Signed z){if(t>=3)z=lift(U(z));return z<0?-z:z;};
                width+=std::min(mag(a+b),mag(a-b));
            }
            if(2*(width+Signed(q)*W)<mm){live.push_back(t);firstLive+=t<3;}
        }
        for(unsigned gamma=0;gamma<=d2;gamma++)for(unsigned t:live){
            U q=qs[t];Signed u=lift(q*c1),v=lift(q*c2);
            Signed lo=v*gamma,width=0;
            for(int j=0;j<k;j++){
                Signed step=u*(Signed(1)<<j);
                if(j>=skip)step+=((gamma>>(j-skip)&1)?-v:v)*(Signed(1)<<(j-skip));
                if(t>=3)step=lift(U(step));
                lo+=std::min<Signed>(0,step);width+=step<0?-step:step;
            }
            env.push_back({U(lo)&mm,U(std::min<Signed>(width,mm))});
        }
        centers.reserve((2*d+1)*(2*d2+1));
        for(int a=-int(d);a<=int(d);a++)for(int b=-int(d2);b<=int(d2);b++)
            centers.push_back({(c1*U(a)+c2*U(b))&mm,a,b});
        std::sort(centers.begin(),centers.end(),[](auto a,auto b){return a.value<b.value;});
        offsets.resize((1u<<bucketBits)+1);
        size_t where=0;
        for(unsigned i=0;i<(1u<<bucketBits);i++){
            while(where<centers.size() && (centers[where].value>>(p-bucketBits))<i)++where;
            offsets[i]=where;
        }
        offsets.back()=centers.size();
        for(unsigned x=0;x<=visible;x++)for(unsigned y=0;y<=visible;y++)for(unsigned j=0;j<2;j++)
            allow[x^y]|=1u<<(((x+G)^(y+(G>>30)+j))&visible);
    }
    Record record(U x)const{
        U z=x*I2&mm,y=z^(z>>27)^(z>>54);
        unsigned a=(y>>s1)&d,b=(y>>s2)&d2;
        return {I1*(y&keep),a,b,(a>>skip)^b};
    }
    bool axis(Record h,Record l,U v,unsigned t,Stats& st)const{
        ++st.axis_calls;
        auto a=env[h.profile*live.size()+t],b=env[l.profile*live.size()+t];
        U q=qs[live[t]];Wide width=Wide(a.width)+b.width+2*Wide(q)*W;
        U start=(v*q+a.low-b.low-b.width-q*W)&mm;
        return ((-start)&mm)<=width;
    }
    bool support(Record h,Record l,U v,Stats& st)const{
        ++st.queries;
        const U lo=(-v-W)&mm,hi=(-v+W)&mm;
        auto range=[&](U low,U high){
            unsigned first=offsets[low>>(p-bucketBits)],end=offsets[1+(high>>(p-bucketBits))];st.offsets+=2;
            // The first bucket may contain unrelated positions. Binary retreat costs
            // only logged key loads and avoids scanning at fine cuts with coarse tables.
            unsigned right=end;
            while(first<right){
                unsigned mid=first+(right-first)/2;++st.center_reads;
                if(centers[mid].value<low)first=mid+1;else right=mid;
            }
            for(unsigned i=first;i<end;i++){
                ++st.center_reads;const auto& c=centers[i];if(c.value>high)break;
                ++st.inside;
                U raw=v+c1*U(c.x)+c2*U(c.y);
                U err=((raw+W)&mm)-W,top=(((err-raw)>>p)*K1)&d;
                if(physical){
                    ++st.delta_queries;
                    if(!physical->accepts(visible+1,l.base,err,st.delta_reads))continue;
                }
                if(carry.accepts(h,l,c.x,c.y,top,k,skip,st))return true;
            }
            return false;
        };
        return lo<=hi?range(lo,hi):(range(lo,mm)||range(0,hi));
    }
    U slot(U a,U b,U c)const{return (a*axes[1].bins+b)*axes[2].bins+c;}
    U cell(U v,unsigned j)const{return ((v*axes[j].q)&mm)>>axes[j].shift;}
    U payload()const{return (physical?sizeof(Displacements):0)+centers.size()*sizeof(Center)+env.size()*sizeof(Projection)+offsets.size()*4+qs.size()*8+live.size()*4+sizeof(carry)+sizeof(axes)+sizeof(allow);}
};
struct Section {Pair root;std::vector<Pair> l,r,shared,outer;};
std::vector<Pair> expand(const Basis& b,int start,int width){
    std::vector<Pair> v(1u<<width);
    for(size_t i=1;i<v.size();i++)v[i]=v[i&(i-1)]^b[start+std::countr_zero(i)];
    return v;
}
template<class Emit>
void report(const Index& idx,const Section& s,Stats& st,Emit emit){
    Model f(64);std::vector<int> heads(idx.axes[0].bins*idx.axes[1].bins*idx.axes[2].bins),next(s.l.size());
    std::vector<Record> rec(s.l.size());
    Pair root=s.root;U blocks=1ull<<s.outer.size();
    for(U b=0;b<blocks;b++){
        ++st.blocks;std::fill(heads.begin(),heads.end(),-1);
        for(unsigned i=0;i<s.l.size();i++){
            auto a=rec[i]=idx.record(root.l^s.l[i].l);++st.posts;++st.left_posts;
            U j=idx.slot(idx.cell(a.base,0),idx.cell(a.base,1),idx.cell(a.base,2));
            next[i]=heads[j];heads[j]=i;
        }
        for(auto t:s.r){
            auto h=idx.record(root.h^t.h);++st.posts;
            U bins[3][3];int cnt[3];
            for(int j=0;j<3;j++){
                U n=idx.axes[j].bins,mid=idx.cell(h.base-G,j);cnt[j]=std::min<U>(3,n);
                for(int a=0;a<cnt[j];a++)bins[j][a]=(mid+a-1)&(n-1);
            }
            for(int x=0;x<cnt[0];x++)for(int y=0;y<cnt[1];y++)for(int z=0;z<cnt[2];z++){
                ++st.probes;
                for(int i=heads[idx.slot(bins[0][x],bins[1][y],bins[2][z])];i>=0;i=next[i]){
                    ++st.entries;auto l=rec[i];U v=h.base-l.base-G;
                    unsigned j=0;
                    while(j<idx.firstLive&&idx.axis(h,l,v,j,st))++j;
                    if(j<idx.firstLive)continue;
                    ++st.three;
                    while(j<idx.live.size()&&idx.axis(h,l,v,j,st))++j;
                    if(j<idx.live.size())continue;
                    ++st.wrapped;
                    if(!(idx.allow[l.base&idx.visible]>>(h.base&idx.visible)&1))continue;
                    ++st.stride;
                    if(!idx.support(h,l,v,st))continue;
                    ++st.ideal;
                    for(auto sh:s.shared){
                        ++st.checks;Pair pair=root^t^s.l[i]^sh;
                        if(idx.physical){
                            U x=I1*f.y(pair.l),y=I1*f.y(pair.h);
                            if(!idx.physical->accepts(16,x,y-x-G,st.delta_reads))continue;
                            ++st.equality_tests;
                            U u=f.unshift(x,30);
                            if(f.unshift(y,30)==u+G){emit(u);++st.output;}
                        }else{
                            U u=f.u(pair.l);
                            if(f.f(u+G)==pair.h){emit(u);++st.output;}
                        }
                    }
                }
            }
        }
        if(b+1<blocks)root=root^s.outer[std::countr_zero(b+1)];
    }
}
std::vector<U> oracle(const Section& s){
    // Enumerate the section in a different order. Derive seeds on the right and evaluate both outputs forward.
    Model f(64);std::vector<U> hit;U blocks=1ull<<s.outer.size();
    for(U b=0;b<blocks;b++){
        Pair base=s.root;
        for(unsigned j=0;j<s.outer.size();j++)if((b>>j)&1)base=base^s.outer[j];
        for(auto t:s.shared)for(auto l:s.l)for(auto r:s.r){
            Pair v=base^r^t^l;U u=f.u(v.h)-G;
            if(f.f(u)==v.l && f.f(u+G)==v.h)hit.push_back(u);
        }
    }
    std::sort(hit.begin(),hit.end());return hit;
}
std::array<Row,64> matrix_rows(const std::string &path,bool minecraft){
    std::array<Row,64> rows;std::ifstream in(path);
    for(auto &r:rows){
        if(!(in>>std::hex>>r.l>>r.h>>r.rhs)||r.rhs<0||r.rhs>1)throw std::runtime_error("invalid matrix");
        if(minecraft){r.l^=r.l<<31;r.h^=r.h<<31;}
    }
    std::string extra;if(in>>extra)throw std::runtime_error("extra matrix rows");
    return rows;
}
Section matrix_section(int k,const std::string &path,U first,int bits,bool minecraft){
    auto graph=solve(matrix_rows(path,minecraft));Split split(64,k,graph.axes);
    if(bits<0||bits>64||(first&mask(bits)))throw std::runtime_error("invalid affine coordinate range");
    int c=split.shared,privateBits=k-c;
    Section s{graph.base^at(split.axes,first),expand(split.axes,c,std::clamp(bits-c,0,privateBits)),
              expand(split.axes,k,std::clamp(bits-k,0,privateBits)),expand(split.axes,0,std::min(bits,c)),{}};
    for(int j=split.inner;j<bits;j++)s.outer.push_back(split.axes[j]);
    return s;
}
void print_seed(U u,bool minecraft){
    if(minecraft)std::cout<<std::bit_cast<std::int64_t>(u^0x6a09e667f3bcc909ull)<<'\n';
    else std::cout<<std::hex<<u<<'\n';
}
int main(int argc,char**argv)try{
    if(argc<3)throw std::runtime_error("native audit k [prefixBits] | native solve k prefixBits matrix first bits");
    std::string mode=argv[1];int k=std::stoi(argv[2]);unsigned pref=argc>3?std::stoul(argv[3]):16;
    auto here=std::filesystem::canonical("/proc/self/exe").parent_path();
    Index index(k,pref,(here/"palette.txt").string());Model f(64);
    bool delta=mode=="delta"||mode=="minecraft-delta"||mode=="audit-delta";
    if(delta)index.physical=std::make_unique<Displacements>((here/"displacement.bin").string());
    if(mode=="solve"||mode=="minecraft"||mode=="delta"||mode=="minecraft-delta"){
        if(argc!=7)throw std::runtime_error("expected matrix first bits");
        bool minecraft=mode=="minecraft"||mode=="minecraft-delta";
        Section s=matrix_section(k,argv[4],std::stoull(argv[5],nullptr,0),std::stoi(argv[6]),minecraft);
        Stats st;report(index,s,st,[&](U u){print_seed(u,minecraft);});return 0;
    }
    if(mode!="audit"&&mode!="audit-delta")throw std::runtime_error("unknown mode");
    for(int family=0;family<4;family++){
        U rng=721235+k*117+family;auto a=random_matrix(64,rng),b=random_matrix(64,rng);Basis base{};
        for(int j=0;j<64;j++)base[j]={family==2?a.col[j]:(family==1&&j<2?0:a.col[j]),family==2?a.col[j]:(family==1&&j>=2&&j<4?0:b.col[j])};
        Split split(64,k,base);int c=split.shared,pr=k-c;
        int take=std::min(pr,k<9?k:(k<=10?7:4)),sharedTake=std::min(8,c);
        int outside=std::min(64-split.inner,k<=8?18-2*take-sharedTake:1);
        U plant=randword(rng);Section s{{f.f(plant+G),f.f(plant)},expand(split.axes,c,take),expand(split.axes,k,take),expand(split.axes,0,sharedTake),{}};
        for(int j=0;j<outside;j++)s.outer.push_back(split.axes[split.inner+j]);
        if(family==3)s.root={randword(rng),randword(rng)};
        s.root=s.root^s.l[randword(rng)%s.l.size()]^s.r[randword(rng)%s.r.size()]^s.shared[randword(rng)%s.shared.size()];
        for(auto x:s.outer)if(randword(rng)&1)s.root=s.root^x;
        Stats st;std::vector<U> hits;auto start=Clock::now();report(index,s,st,[&](U u){hits.push_back(u);});
        auto stop=Clock::now();auto brute=oracle(s);std::sort(hits.begin(),hits.end());
        if(brute!=hits || (family<3&&!std::binary_search(hits.begin(),hits.end(),plant)))throw std::runtime_error("sorted oracle mismatch");
        auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
        U pairs=s.l.size()*s.r.size()*(1ull<<outside);
        // Logical index accesses. Section input vectors, output and scalar metadata are separate.
        Wide reads=4*(st.left_posts+st.probes+st.entries)+sizeof(Record)*st.entries+
            (2*sizeof(Projection)+sizeof(U)+sizeof(unsigned))*st.axis_calls+4*(st.wrapped+st.offsets)+
            8*(st.center_reads+st.inside)+st.dp;
        Wide writes=(8+sizeof(Record))*st.left_posts+
            4*st.blocks*index.axes[0].bins*index.axes[1].bins*index.axes[2].bins;
        std::cout<<k<<','<<family<<','<<c<<','<<pairs*s.shared.size()<<','<<dec(st.posts)<<','<<dec(st.probes)<<','<<dec(st.entries)<<','<<dec(st.three)<<','<<dec(st.wrapped)<<','<<dec(st.stride)<<','<<dec(st.offsets)<<','<<dec(st.center_reads)<<','<<dec(st.inside)<<','<<dec(st.dp)<<','<<dec(st.ideal)<<','<<dec(st.checks)<<','<<dec(st.output)<<','<<index.payload()<<','<<ns<<','<<dec(st.axis_calls)<<','<<dec(reads)<<','<<dec(writes);
        if(delta)std::cout<<','<<dec(st.delta_queries)<<','<<dec(st.equality_tests)<<','<<dec(st.delta_reads);
        std::cout<<'\n';
    }
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
