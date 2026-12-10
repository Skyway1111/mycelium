#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <fstream>
#include <string>
#include <vector>

using Word=uint64_t;
constexpr Word stride=0x9e3779b97f4a7c15ull, multiplier=0xbf58476d1ce4e5b9ull;
Word mask(int n) { return (Word(1)<<n)-1; }

struct Quotient {
    std::array<Word,64> pivots{};
    int bits,dimension;
    std::vector<unsigned> table;
    Quotient(int n,int b,int k,int d):bits(d),dimension(d) {
        for(int j=n-k;j<n;++j){
            Word col=0;
            for(int v=j;v>=0;v-=b) if(v<d) col^=Word(1)<<v;
            while(col){
                int t=std::bit_width(col)-1;
                if(!pivots[t]){pivots[t]=col;--dimension;break;}
                col^=pivots[t];
            }
        }
        table.resize(Word(1)<<d);
        std::vector<unsigned> cols(d);
        for(int i=0;i<d;++i){
            Word v=Word(1)<<i;
            for(int j=d-1;j>=0;--j) if((v>>j)&1) v^=pivots[j];
            for(int j=0,z=0;j<d;++j) if(!pivots[j]) cols[i]|=((v>>j)&1)<<(z++);
        }
        for(unsigned i=1;i<table.size();++i)table[i]=table[i&(i-1)]^cols[std::countr_zero(i)];
    }
    unsigned key(Word v)const{return table[v&mask(bits)];}
};
struct Components {
    std::vector<unsigned> parent;
    explicit Components(int n):parent(n){std::iota(parent.begin(),parent.end(),0u);}
    unsigned find(unsigned a) {while(a!=parent[a])a=parent[a]=parent[parent[a]];return a;}
    void merge(unsigned a,unsigned b) {a=find(a);b=find(b);if(a!=b)parent[b]=a;}
};
int main(int argc,char** argv){
    if(argc!=2)return 2;
    int n=std::atoi(argv[1]);if(n<12||n>28)return 2;
    int a=(30*n+32)/64,b=(27*n+32)/64,k=std::max(1,a/4),q=(23*n+32)/64,p=a+q;
    Quotient l(n,b,k,p),r(n,b,k+1,q);
    unsigned nx=1u<<l.dimension,ny=1u<<r.dimension;
    if(ny>64)return 1;
    std::vector<Word> rows(nx);
    std::vector<uint16_t> samples(Word(nx)*ny);
    for(Word u=0;u<=mask(n);++u){
        Word h=(u+stride)&mask(n);
        unsigned i=l.key((u^(u>>a))*multiplier), j=r.key((h^(h>>a))*multiplier);
        rows[i]|=Word(1)<<j;
        ++samples[Word(i)*ny+j];
    }
    if(ny<=16){
        std::vector<unsigned> histogram(1u<<ny);
        for(Word row:rows)++histogram[row];
        std::ofstream patterns("patterns_"+std::to_string(n)+".txt");
        for(unsigned i=0;i<histogram.size();++i)if(histogram[i])patterns<<i<<" "<<histogram[i]<<"\n";
    }
    if(n==24){
        std::ofstream patterns("patterns_24.bin",std::ios::binary);
        patterns.write(reinterpret_cast<const char*>(rows.data()),rows.size()*sizeof(Word));
    }
    Components comp(ny);
    Word edges=0;
    std::vector<Word> co(ny);
    for(Word row:rows){
        if(!row)return 4;
        edges+=std::popcount(row);
        unsigned first=std::countr_zero(row);
        Word novel=row&~co[first];co[first]|=row;
        while(novel){comp.merge(first,std::countr_zero(novel));novel&=novel-1;}
    }
    std::vector<std::vector<Word>> pair_mass(ny,std::vector<Word>(ny));
    std::vector<std::vector<Word>> raw_mass(ny,std::vector<Word>(ny));
    for(unsigned x=0;x<nx;++x){
        Word row=rows[x];
        auto* counts=&samples[Word(x)*ny];
        unsigned d=std::popcount(row);
        unsigned mass=(1u<<20)/(d*d);
        for(Word a=row;a;a&=a-1){
            unsigned i=std::countr_zero(a);
            for(Word b=a&(a-1);b;b&=b-1){
                unsigned j=std::countr_zero(b);
                pair_mass[i][j]+=mass;
                raw_mass[i][j]+=unsigned(counts[i])*counts[j];
            }
        }
    }
    std::ofstream weights("quotient_weights_"+std::to_string(n)+".txt");
    weights<<nx<<" "<<ny<<"\n";
    for(auto &row:pair_mass){for(Word c:row)weights<<c<<" ";weights<<"\n";}
    std::ofstream raw("raw_weights_"+std::to_string(n)+".txt");
    raw<<nx<<" "<<ny<<" "<<((Word(1)<<n)/nx)<<"\n";
    for(auto &row:raw_mass){for(Word c:row)raw<<c<<" ";raw<<"\n";}
    unsigned comps=0;
    for(unsigned j=0;j<ny;++j)comps+=comp.find(j)==j;
    std::vector<unsigned> mono(ny);
    for(unsigned parity=1;parity<ny;++parity){
        Word classes=0;
        for(unsigned y=0;y<ny;++y)if(std::popcount(parity&y)&1)classes|=Word(1)<<y;
        for(Word row:rows) if(!(row&classes)||!(row&~classes))++mono[parity];
    }
    unsigned mono_max=*std::max_element(mono.begin()+1,mono.end());
    // All contiguous windows, exact one-sided replication and multiplicity.
    double best=1.e30;
    int best_start=0,best_len=0;
    Word best_hits=0;
    for(int len=1;len<=r.dimension;++len){
        unsigned bins=1u<<len;
        for(int start=0;start+len<=r.dimension;++start){
            std::vector<Word> classes(bins);
            for(unsigned y=0;y<ny;++y)classes[(y>>start)&(bins-1)]|=Word(1)<<y;
            Word hits=0;
            for(Word row:rows)for(Word c:classes)hits+=(row&c)!=0;
            double L=double(hits)/nx,score=L*L*L*L/bins;
            if(score<best){best=score;best_start=start;best_len=len;best_hits=hits;}
        }
    }
    std::cout<<"{\"n\":"<<n<<",\"p\":"<<p<<",\"q\":"<<q<<",\"kL\":"<<k<<",\"kR\":"<<k+1
       <<",\"long_keys\":"<<nx<<",\"short_keys\":"<<ny<<",\"edges\":"<<edges<<",\"components\":"<<comps
       <<",\"best_binary_parity_monochrome_rows\":"<<mono_max<<",\"best_nonempty_window_start\":"<<best_start
       <<",\"window_length\":"<<best_len<<",\"window_memberships\":"<<best_hits<<",\"window_score\":"<<best<<"}\n";
}
