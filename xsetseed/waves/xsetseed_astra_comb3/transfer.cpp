#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <map>
#include <unordered_map>
#include <vector>
using U=uint64_t;
using Time=std::chrono::steady_clock;
constexpr U K1=0xbf58476d1ce4e5b9ULL,K2=0x94d049bb133111ebULL,G=0x9e3779b97f4a7c15ULL;
U mask(int n){return n==64?~U(0):(U(1)<<n)-1;}
double elapsed(Time::time_point t){return std::chrono::duration<double>(Time::now()-t).count();}
struct Key{
    U a,b;
    unsigned state,parity;
    bool operator==(const Key&)const=default;
};
struct Hash{
    size_t operator()(const Key&x)const{
        U h=x.a+0x9e3779b97f4a7c15ULL*(1+x.b);
        h^=U(x.parity)*0xbf58476d1ce4e5b9ULL + x.state;
        h^=h>>30;h*=0x94d049bb133111ebULL;
        return h^(h>>31);
    }
};
using Row=std::pair<U,U>;
unsigned parity(const std::vector<Row>&rows,U x,U y){
    unsigned out=0;
    for(size_t j=0;j<rows.size();++j)
        out|=((std::popcount(x&rows[j].first)^std::popcount(y&rows[j].second))&1U)<<j;
    return out;
}
void carry(bool filtered){
    int m,fixed,r,initial;U left,right;
    std::cin>>m>>fixed>>initial>>left>>right>>r;
    unsigned target=0;if(filtered) std::cin>>target;
    std::vector<Row> rows(r);
    for(auto &[a,b]:rows)std::cin>>a>>b;
    using Labels=std::array<int,4>;
    std::vector<std::vector<Labels>> layers(m);
    for(int i=fixed;i<m;i++){
        unsigned len;std::cin>>len;layers[i].resize(len);
        for(auto &t:layers[i])for(auto &s:t)std::cin>>s;
    }
    std::vector<std::array<unsigned,4>> change(m);
    for(int i=fixed;i<m;i++)for(int q=0;q<4;q++)
        change[i][q]=parity(rows,U(q&1)<<i,U(q>>1)<<i);
    std::vector<std::array<unsigned,16>> suffix(m+1);
    for(int i=m-1;i>=fixed;i--){
        suffix[i]=suffix[i+1];
        for(int c:{1,2}){
            unsigned v=change[i][c];
            while(v){
                int j=std::bit_width(v)-1;
                if(!suffix[i][j]){suffix[i][j]=v;break;}
                v^=suffix[i][j];
            }
        }
    }
    auto begin=Time::now();
    std::unordered_map<Key,U,Hash> cur,nxt;
    U l=K2*left&mask(m),h=K2*right&mask(m);
    cur[{l>>fixed,h>>fixed,(unsigned)initial,parity(rows,l&mask(fixed),h&mask(fixed))}]=1;
    std::vector<U> sizes={1};U edges=0,tests=0;
    for(int i=fixed;i<m;i++){
        nxt.clear();
        for(const auto &[v,num]:cur)for(int j=0;j<4;j++){
            int s=layers[i][v.state][j];
            if(s<0)continue;
            U a=(v.a+(j&1)*K2)&mask(m-i),b=(v.b+(j>>1)*K2)&mask(m-i);
            unsigned q=(a&1)+2*(b&1);
            unsigned nextParity=v.parity^change[i][q];
            tests++;
            if(filtered){
                unsigned residual=target^nextParity;
                while(residual){
                    unsigned pivot=suffix[i+1][std::bit_width(residual)-1];
                    if(!pivot)break;
                    residual^=pivot;
                }
                if(residual)continue;
            }
            nxt[{a>>1,b>>1,(unsigned)s,nextParity}]+=num;
            edges++;
        }
        cur.swap(nxt);sizes.push_back(cur.size());
    }
    if(filtered){
        U count=0;
        for(const auto &[key,c]:cur)count+=c;
        std::cout<<"{\"size\":"<<count<<",\"tests\":"<<tests<<",\"edges\":"<<edges<<",\"seconds\":"<<elapsed(begin)<<",\"states\":[";
        for(size_t i=0;i<sizes.size();i++)std::cout<<(i?",":"")<<sizes[i];
        std::cout<<"]}\n";
        return;
    }
    std::vector<U> counts(1<<r);
    for(const auto &[key,c]:cur)counts[key.parity]+=c;
    double secs=elapsed(begin);
    U tot=0,empty=0;
    for(U v:counts){tot+=v;empty+=!v;}
    std::cout<<"{\"tests\":"<<tests<<",\"edges\":"<<edges<<",\"states\":[";
    for(size_t i=0;i<sizes.size();i++)std::cout<<(i?",":"")<<sizes[i];
    std::cout<<"],\"size\":"<<tot<<",\"empty\":"<<empty<<",\"target0\":"<<counts[0]<<",\"seconds\":"<<secs<<"}\n";
}
void seed(){
    int n,free,r;U base;
    std::cin>>n>>free>>base>>r;
    std::vector<Row> rows(r);for(auto &[a,b]:rows)std::cin>>a>>b;
    const int a=(30*n+32)/64,b=(27*n+32)/64;
    auto mix=[&](U u){u&=mask(n);U y=((u^(u>>a))*K1)&mask(n);return ((y^(y>>b))*K2)&mask(n);};
    // XOR lookup for evaluating every requested output row together.
    std::array<std::array<unsigned,256>,16> lut{};
    for(int j=0;j<(n+7)/8;j++)for(U v=1;v<256;v++){
        lut[j][v]=parity(rows,v<<(8*j),0);
        lut[8+j][v]=parity(rows,0,v<<(8*j));
    }
    auto start=Time::now();
    std::vector<unsigned> labels(U(1)<<free);
    for(unsigned i=0;i<labels.size();i++){
        U x=mix(base+i),y=mix(base+i+G);
        unsigned z=0;
        for(int j=0;j<(n+7)/8;j++){z^=lut[j][x&255]^lut[8+j][y&255];x>>=8;y>>=8;}
        labels[i]=z;
    }
    double emit=elapsed(start);
    start=Time::now();
    for(auto &v:labels)v=(v==0);
    std::vector<unsigned> previousCounts={0,1};
    std::vector<size_t> widths={2};
    std::vector<U> zeroBlocks;
    struct Node {unsigned left,right,count;};
    std::vector<std::vector<Node>> levels(free+1);
    levels[0]={{0,0,0},{0,0,1}};
    U nodesBuilt=0;
    for(unsigned i=0;i<(unsigned)free;i++){
        std::unordered_map<U,unsigned> ids;
        std::vector<unsigned> count;
        U zeros=0;
        for(size_t j=0;j<labels.size();j+=2){
            U left=labels[j],right=labels[j+1];
            U pair=(left<<32)|right;
            auto [it,inserted]=ids.try_emplace(pair,ids.size());
            if(inserted){
                count.push_back(previousCounts[left]+previousCounts[right]);
                levels[i+1].push_back({(unsigned)left,(unsigned)right,count.back()});
            }
            labels[j/2]=it->second;
            zeros+=count[it->second]==0;
        }
        nodesBuilt+=ids.size();widths.push_back(ids.size());zeroBlocks.push_back(zeros);
        labels.resize(labels.size()/2);previousCounts.swap(count);
    }
    double build=elapsed(start);
    int k=std::min(free,r);
    start=Time::now();
    U zero=0,total=0;
    for(U prefix=0;prefix<(U(1)<<(free-k));prefix++){
        unsigned id=labels[0];
        for(int level=free;level>k;level--){
            const auto &node=levels[level][id];
            id=((prefix>>(level-k-1))&1)?node.right:node.left;
        }
        unsigned ways=levels[k][id].count;
        zero+=!ways;total+=ways;
    }
    if(zero!=zeroBlocks[k-1] || total!=previousCounts[labels[0]])std::abort();
    std::cout<<"{\"query_k\":"<<k<<",\"all_queries_seconds\":"<<elapsed(start)<<",\"emit_seconds\":"<<emit<<",\"build_seconds\":"<<build<<",\"nodes\":"<<nodesBuilt<<",\"hits\":"<<previousCounts[labels[0]]<<",\"widths\":[";
    for(size_t i=0;i<widths.size();i++)std::cout<<(i?",":"")<<widths[i];
    std::cout<<"],\"empty_blocks\":[";
    for(size_t i=0;i<zeroBlocks.size();i++)std::cout<<(i?",":"")<<zeroBlocks[i];
    std::cout<<"]}\n";
}
struct Pipeline{
    std::array<U,2> raw{},middle{},carry1{},carry2{};
    unsigned add=0,syndrome=0;
    bool operator==(const Pipeline&)const=default;
};
struct PipelineHash{
    size_t operator()(const Pipeline&v)const{
        U h=v.add+65537*U(v.syndrome);
        for(int i=0;i<2;i++){
            h=(h^v.raw[i])*K1;
            h=(h^v.middle[i])*K2;
            h=(h^v.carry1[i])*K1;
            h=(h^v.carry2[i])*K2;
        }
        return h^(h>>32);
    }
};
void joint(){
    int n,free,r;U base;
    std::cin>>n>>free>>base>>r;
    std::vector<Row> rows(r);for(auto &[l,h]:rows)std::cin>>l>>h;
    int a=(30*n+32)/64,b=(27*n+32)/64;
    std::vector<std::array<unsigned,4>> changes(n);
    for(int i=0;i<n;i++)for(int q=0;q<4;q++)
        changes[i][q]=parity(rows,U(q&1)<<i,U(q>>1)<<i);
    std::unordered_map<Pipeline,U,PipelineHash> cur,nxt;
    cur[Pipeline{}]=1;
    std::vector<U> widths={1};
    U edges=0;
    auto start=Time::now();
    for(int t=0;t<n+a+b;t++){
        nxt.clear();
        int j=t-a,i=j-b;
        unsigned lo=t<free?0U:(t<n?unsigned(base>>t&1):0U);
        unsigned hi=t<free?1U:lo;
        for(const auto &[v,count]:cur)for(unsigned u=lo;u<=hi;u++){
            Pipeline w=v;
            unsigned total=t<n?u+unsigned((G>>t)&1)+v.add:0;
            w.add=t+1<n?total>>1:0;
            unsigned code=0;
            for(int branch=0;branch<2;branch++){
                U raw=branch?(total&1):u;
                U old=v.raw[branch]&1;
                w.raw[branch]=(v.raw[branch]>>1)|(raw<<(a-1));
                if(j<0)continue;
                U y=0;
                if(j<n){
                    U q=(v.carry1[branch]+(old^raw)*K1)&mask(n-j);
                    y=q&1;w.carry1[branch]=q>>1;
                }
                old=v.middle[branch]&1;
                w.middle[branch]=(v.middle[branch]>>1)|(y<<(b-1));
                if(i<0)continue;
                U q=(v.carry2[branch]+(old^y)*K2)&mask(n-i);
                w.carry2[branch]=q>>1;
                code|=unsigned(q&1)<<branch;
            }
            if(i>=0)w.syndrome^=changes[i][code];
            nxt[w]+=count;edges++;
        }
        cur.swap(nxt);widths.push_back(cur.size());
    }
    std::vector<U> buckets(1<<r);
    for(const auto &[s,v]:cur)buckets[s.syndrome]+=v;
    U ct=0;for(U v:buckets)ct+=v;
    if(ct!=(U(1)<<free))std::abort();
    std::cout<<"{\"hits\":"<<buckets[0]<<",\"edges\":"<<edges<<",\"seconds\":"<<elapsed(start)<<",\"widths\":[";
    for(size_t k=0;k<widths.size();k++)std::cout<<(k?",":"")<<widths[k];
    std::cout<<"]}\n";
}
int main(int argc,char **argv){
    if(argc!=2)return 1;
    std::string op=argv[1];
    if(op=="carry" || op=="filtered")carry(op=="filtered");else if(op=="seed")seed();else if(op=="joint")joint();else return 1;
}
