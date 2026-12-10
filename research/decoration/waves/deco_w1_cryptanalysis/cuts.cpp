#include "tile.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <string>
#include <random>
#include <vector>
using namespace deco;
using std::cout;
using Row=std::vector<U>;
using Matrix=std::vector<Row>;
std::mt19937_64 rng(0xc0133123);

// Eight sample columns per elimination sweep. Tables also handle deficient pivot blocks.
unsigned rankof(Matrix a,unsigned columns) {
    unsigned rank=0, rows=a.size(),words=(columns+63)/64;
    std::vector<U> table(256*words);
    for(unsigned c=0;c<columns && rank<rows;c+=8) {
        unsigned n=0, at=c/64, shift=c%64;
        auto byte=[&](unsigned row){return unsigned(a[row][at]>>shift)&255;};
        std::array<unsigned,8> basis{},labels{};
        for(unsigned i=rank;i<rows && n<8;++i) {
            unsigned x=byte(i),r=x;
            while(r) {
                unsigned p=std::bit_width(r)-1;
                if(!basis[p]) {basis[p]=r;break;}
                r^=basis[p];
            }
            if(r) {std::swap(a[rank+n],a[i]); labels[n++]=x;}
        }
        unsigned stride=words-at;
        std::fill_n(table.data(),stride,0);
        std::array<unsigned,256> keys{};
        for(unsigned i=0;i<n;++i) for(unsigned k=0;k<(1U<<i);++k) {
            unsigned key=keys[k]^labels[i]; keys[k+(1U<<i)]=key;
            U *dest=&table[key*stride], *src=&table[keys[k]*stride];
            for(unsigned j=0;j<stride;++j) dest[j]=src[j]^a[rank+i][at+j];
        }
        rank+=n;
        for(unsigned i=rank;i<rows;++i) {
            unsigned key=byte(i);
            if(!key) continue;
            const U* t=&table[key*stride];
            for(unsigned j=0;j<stride;++j) a[i][at+j]^=t[j];
        }
    }
    return rank;
}

template<unsigned N> struct Word {
    static constexpr U M=mask(N);
    static constexpr unsigned H=N/2;
    static constexpr unsigned sc(unsigned v){return (v*N+32)/64;}
    static U rot(U x,unsigned k){return ((x<<k)|(x>>(N-k)))&M;}
    static U mixn(U x){
        x&=M; x=((x^(x>>sc(30)))*k1)&M;
        x=((x^(x>>sc(27)))*k2)&M; return x^(x>>sc(31));
    }
    static void advance(U& l,U& h){
        U t=l^h;l=(rot(l,sc(49))^t^(t<<sc(21)))&M;h=rot(t,sc(28));
    }
    static U out(U l,U h){return (rot((l+h)&M,sc(17))+l)&M;}
    static std::pair<U,U> pair(U s) {
        U u=(s^silver)&M,l=mixn(u),h=mixn(u+gold);
        auto word=[&](){
            U a=out(l,h)>>H;advance(l,h);U b=out(l,h)>>H;advance(l,h);
            return (((a<<H)+b-((b>>(H-1))<<H))&M)|1;
        };
        U a=word();return {a,word()};
    }
    static unsigned info(U s) {
        U u=(s^silver)&M,l=mixn(u),h=mixn(u+gold);
        advance(l,h);unsigned a=(out(l,h)>>(H+1))&1;
        advance(l,h);advance(l,h);
        return a|(unsigned((out(l,h)>>(H+1))&1)<<1);
    }
};
template<unsigned N> void cuts() {
    using W=Word<N>;
    for(unsigned cut:{W::sc(27),W::sc(30),W::sc(32)}) {
        unsigned d=std::min({11U,cut-5,N-cut}),n=1U<<d;
        U base=rng()&W::M&~((mask(d)<<5)|(mask(d)<<cut));
        base=(base&~31ULL)|8;
        std::array<Matrix,3> a;
        for(auto& m:a) m=Matrix(n,Row((n+63)/64));
        for(unsigned i=0;i<n;++i) for(unsigned j=0;j<n;++j) {
            unsigned p=W::info(base|(U(i)<<5)|(U(j)<<cut));
            for(unsigned k=1;k<=3;++k)
                a[k-1][i][j/64]|=U(std::popcount(p&k)&1)<<(j%64);
        }
        cout<<"rawcut n="<<N<<" cut="<<cut<<" side="<<n<<" ranks=";
        for(auto& m:a) cout<<rankof(std::move(m),n)<<" ";
        cout<<"\n";
    }
}
template<unsigned N> void solutions() {
    using W=Word<N>;
    constexpr std::array<std::pair<int,int>,7> coords={{{5,7},{1,0},{0,1},{1,1},{1,-1},{8,32},{-16,0}}};
    std::array<std::vector<U>,coords.size()> direct{},sieve{};
    std::array<U,coords.size()> targets;
    U planted=(rng()&W::M&~31ULL)|8;
    auto [pa,pb]=W::pair(planted);
    for(unsigned i=0;i<coords.size();++i) {
        auto [x,z]=coords[i];targets[i]=(planted^(16*(x*pa+z*pb)))&W::M;
    }
    // For n<=24 scan the entire word. At 32 scan the common 27-bit parent lane.
    U step=N==32?32:1, start=N==32?8:0;
    for(U s=start;s<=W::M;s+=step) {
        auto [a,b]=W::pair(s);
        for(unsigned i=0;i<coords.size();++i) {
            auto [x,z]=coords[i];
            if(((s^(16*(x*a+z*b)))&W::M)==targets[i]) direct[i].push_back(s);
        }
    }
    for(unsigned i=0;i<coords.size();++i) {
        auto [x,z]=coords[i];unsigned v=std::countr_zero(U(x)|U(z));
        unsigned q=std::min(5+v,N);
        U res=(targets[i]^((U(x)+U(z))*16))&mask(q);
        for(U s=res;s<=W::M;s+=U(1)<<q) {
            unsigned k=W::info(s);
            U expected=(((targets[i]^s)>>(4+v))-U((x+z)/(1<<v)))>>1;
            unsigned taps=unsigned((U(x)>>v)&1)|unsigned((U(z)>>v)&1)<<1;
            if(((std::popcount(k&taps)^expected)&1)!=0) continue;
            auto [a,b]=W::pair(s);
            if(((s^(16*(x*a+z*b)))&W::M)==targets[i]) sieve[i].push_back(s);
        }
        assert(sieve[i]==direct[i] && std::find(sieve[i].begin(),sieve[i].end(),planted)!=sieve[i].end());
    }
    cout<<"lists n="<<N<<" direct_seeds="<<(U(1)<<N)/step<<" matches=";
    for(auto &l:direct) cout<<l.size()<<" ";
    cout<<"\n";
}
void native_links() {
    for(unsigned i=0;i<10000;++i){
        U s=rng(),u=s^silver;auto p=ab(State{mix(u),mix(u+gold)});
        assert(Word<64>::pair(s)==p);
        assert(Word<64>::info(s)==(((p.first>>1)&1)|((p.second&2))));
    }
    for(unsigned j=5;j<64;++j) {
        unsigned responsive=0;
        for(unsigned i=0;i<256;++i) {
            U s=(rng()&~31ULL)|8;
            unsigned d=Word<64>::info(s)^Word<64>::info(s^(U(1)<<j));
            for(unsigned tap=1;tap<=3;++tap)
                if(std::popcount(d&tap)&1) responsive|=1U<<tap;
        }
        assert(responsive==14);
    }
    cout<<"bit_influence all 59 free seed inputs influence each of A1,B1,A1 xor B1, suffix 8\n";
    // Check the triangular carry embedding at native width incl. both sides of the diagonal.
    for(unsigned i=0;i<200000;++i) {
        U x=rng()&mask(30),y=rng()&mask(30);
        if(i%3==0) y=(-x)&mask(30);
        if(i%3==1) y=(-x-1)&mask(30);
        State st{x<<33 | (mask(17)<<16),y<<33};
        assert(((st.out()>>33)&1)==(1^(x&1)^((x+y)>>30)));
    }
}
void quad() {
    constexpr unsigned vars=189, dim=1+vars+vars*(vars-1)/2, samples=(dim+127)/64*64;
    Matrix varsamples(vars,Row(samples/64));
    for(unsigned i=0;i<samples;++i) {
        U s=(rng()&~31ULL)|8,u=s^silver;
        std::array<U,4> val{s>>5,mix(u),mix(u+gold),Word<64>::info(s)};
        std::array<unsigned,4> widths{59,64,64,2};
        unsigned index=0;
        for(unsigned w=0;w<4;++w) for(unsigned j=0;j<widths[w];++j)
            varsamples[index++][i/64]|=((val[w]>>j)&1)<<(i%64);
    }
    Matrix a;a.reserve(dim);a.emplace_back(samples/64,~U(0));
    for(auto &r:varsamples) a.push_back(r);
    for(unsigned i=0;i<vars;++i) for(unsigned j=0;j<i;++j) {
        auto& r=a.emplace_back(samples/64);
        for(unsigned k=0;k<samples/64;++k) r[k]=varsamples[i][k]&varsamples[j][k];
    }
    unsigned r=rankof(std::move(a),samples);
    cout<<"quadratic suffix=8 variables="<<vars<<" samples="<<samples<<" rank="<<r<<"/"<<dim<<"\n";
    assert(r==dim);
}
void shatter(unsigned cut,unsigned probes) {
    unsigned patterns=1U<<probes;
    std::array<std::vector<unsigned char>,6> seen;
    std::array<unsigned,6> nseen{};
    for(auto &list:seen) list.resize(patterns);
    std::vector<U> high(probes);
    for(auto &h:high) h=rng() & ~mask(cut);
    assert([&]{auto t=high;std::sort(t.begin(),t.end());return std::adjacent_find(t.begin(),t.end())==t.end();}());
    unsigned i=0,limit=1U<<(cut-5);
    for(;i<limit && *std::min_element(nseen.begin(),nseen.end())<patterns;++i) {
        U low=U(i)<<5|8;
        unsigned a=0,b=0;
        for(unsigned j=0;j<probes;++j) {
            unsigned k=Word<64>::info(low|high[j]);
            a|=(k&1)<<j;b|=(k>>1)<<j;
        }
        unsigned flip=(i&1)?patterns-1:0;
        std::array<unsigned,6> key{a,b,a^b,a^flip,b^flip,a^b^flip};
        for(unsigned k=0;k<6;++k) if(!seen[k][key[k]]) {seen[k][key[k]]=1;++nseen[k];}
    }
    cout<<"shatter cut="<<cut<<" columns="<<probes<<" patterns="<<patterns<<" rows_used="<<i
        <<" observed="<<nseen[0]<<","<<nseen[1]<<","<<nseen[2]<<" accepted="<<nseen[3]<<","<<nseen[4]<<","<<nseen[5]<<"\n";
    assert(*std::min_element(nseen.begin(),nseen.end())==patterns);
}
void distinguish(unsigned cut) {
    assert(cut>=6 && cut<=32);
    std::array<U,64> high;
    for(auto& h:high) h=rng()&~mask(32);
    auto unique=high;std::sort(unique.begin(),unique.end());
    assert(std::adjacent_find(unique.begin(),unique.end())==unique.end());
    unsigned rows=1U<<(cut-5);
    std::array<std::vector<U>,3> keys;
    for(auto& a:keys) a.resize(rows);
    for(unsigned i=0;i<rows;++i) {
        U low=(U(i)<<5)|8,a=0,b=0;
        for(unsigned j=0;j<64;++j) {
            unsigned bits=Word<64>::info(low|high[j]);
            a|=U(bits&1)<<j;b|=U(bits>>1)<<j;
        }
        keys[0][i]=std::min(a,~a);keys[1][i]=std::min(b,~b);
        U c=a^b;keys[2][i]=std::min(c,~c);
    }
    cout<<"row fingerprints cut="<<cut<<" rows="<<rows<<" high_columns=64 duplicate_counts=";
    for(auto& k:keys) {
        std::sort(k.begin(),k.end());
        U dup=0;for(unsigned i=1;i<rows;++i) dup+=k[i]==k[i-1];
        cout<<dup<<" ";assert(dup==0);
    }
    cout<<"\n";
}
int main(int argc,char**argv) {
    std::string mode=argc>1?argv[1]:"quick";
    if(mode=="distinguish"){distinguish(argc>2?std::stoi(argv[2]):32);return 0;}
    if(mode=="shatter"){shatter(27,17);shatter(30,19);shatter(32,20);return 0;}
    if(mode=="quad"){quad();return 0;}
    if(mode=="lists"){solutions<16>();solutions<20>();solutions<24>();solutions<32>();return 0;}
    native_links();cuts<16>();cuts<20>();cuts<24>();cuts<32>();cuts<64>();
}
