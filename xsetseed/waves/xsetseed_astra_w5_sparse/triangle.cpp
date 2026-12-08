#define main lattice_main
#include "../xsetseed_astra_w3_lll/solver.cpp"
#undef main
#include <immintrin.h>
#include <set>

struct Key {
    U kept, bits;
    std::array<U,64> piv{};
    Key(const Model& f,int k,int len):kept(mask(len)),bits(kept) {
        for(int j=f.n-k;j<f.n;++j) {
            U v=f.unshift(1ull<<j,f.b)&bits;
            while(v) {
                int i=std::bit_width(v)-1;
                if(!piv[i]) {piv[i]=v;kept^=1ull<<i;break;}
                v^=piv[i];
            }
        }
    }
    U operator()(U y)const {
        y&=bits;
        for(U z=bits^kept;z;) {
            int i=std::bit_width(z)-1;
            if((y>>i)&1) y^=piv[i];
            z^=1ull<<i;
        }
        return _pext_u64(y,kept);
    }
};

struct Bitmap {
    std::vector<U> words;
    explicit Bitmap(int bits):words(((1ull<<bits)+63)/64){}
    void mark(U p){words[p>>6]|=1ull<<(p&63);}
    bool has(U p)const{return words[p>>6]>>(p&63)&1;}
    U size()const{U count=0;for(auto x:words)count+=std::popcount(x);return count;}
};

Bitmap cover(const Model& f,int q,const Key& left,const Key& right) {
    int s=f.n-2*f.a,p=f.a+q, short_bits=std::popcount(right.kept);
    Bitmap edges(std::popcount(left.kept)+short_bits);
    std::vector<std::set<U>> states(1ull<<s);
    for(U x=0;x<(1ull<<s);++x) for(U z=0;z<(1ull<<s);++z) for(int c=0;c<2;++c) {
        U l=x+(G&mask(s)), h=z+((G>>f.a)&mask(s))+c;
        states[x^z].insert(((h>>s)<<(s+1)) | ((l>>s)<<s) | ((l^h)&mask(s)));
    }
    U digits=mask(q-s);
    for(U long_v=0;long_v<(1ull<<p);++long_v) {
        U mid=(long_v>>(f.a+s))&digits,low=((long_v>>s)^mid)&digits;
        U left_addr=left(K1*long_v)<<short_bits;
        for(U state:states[long_v&mask(s)]) {
            U next_low=low+((G>>s)&digits)+((state>>s)&1);
            U next_mid=mid+((G>>(f.a+s))&digits)+(state>>(s+1));
            U short_v=(state&mask(s)) | (((next_low^next_mid)&digits)<<s);
            edges.mark(left_addr | right(K1*short_v));
        }
    }
    return edges;
}

struct Record { U key; Vec cell; };
bool neighbor(Vec l,Vec h,const Filter& filter) {
    for(int i=0;i<3;++i){
        U mask_bin=filter.ax[i].bins-1, diff=(l[i]-h[i])&mask_bin;
        if(std::min(diff,(-diff)&mask_bin)>1)return false;
    }
    return true;
}

int main(int argc,char** argv) try {
    if(argc!=3)return 2;
    int n=std::stoi(argv[1]);if(n<12||n>24)return 2;
    std::string family=argv[2];
    Model f(n);
    int k=(n<16?1:2),q=std::max(n-2*f.a,(23*n+32)/64),p=f.a+q;
    Key left(f,k,p),right(f,k,q);
    auto edges=cover(f,q,left,right);
    int short_bits=std::popcount(right.kept), key_bits=short_bits+std::popcount(left.kept);
    Bitmap products(key_bits), true_keys(key_bits);
    U rng=1489+n,plant=randword(rng)&f.m;
    auto rows=sample(n,rng,family,{f.f(plant+G),f.f(plant)});
    auto graph=eliminate(rows,n);Split chart(n,k,graph.axes);
    U count=1ull<<(k-chart.shared), common=1ull<<chart.shared,block_count=1ull<<(n-chart.inner);
    std::vector<Pair> rows_delta(count),cols_delta(count),both(common);
    for(U j=0;j<count;++j){rows_delta[j]=at(chart.axes,j<<chart.shared);cols_delta[j]=at(chart.axes,j<<k);}
    for(U i=0;i<common;++i)both[i]=at(chart.axes,i);
    Filter filter(n,k,"../xsetseed_astra_w4_ylang/phases.txt");
    auto rec=[&](U x,bool high) {
        U y=f.unshift(x*I2&filter.m,f.b);
        Vec tag=filter.tag(I1*(y&filter.clear)-(high?G:0));
        for(int i=0;i<3;++i)tag[i]>>=filter.ax[i].shift;
        return Record{high?right(y):left(y),tag};
    };
    U wedges=0,passing=0,leaves=0,triangles=0;
    std::vector<Record> l(count),h(count);
    std::vector<U> hits,expected;
    Pair base=graph.origin;
    for(U a=0;a<block_count;++a) {
        for(U j=0;j<count;++j){l[j]=rec(base.l^rows_delta[j].l,false);h[j]=rec(base.h^cols_delta[j].h,true);}
        // Each witness is keyed by the left grid cell and both quotient keys.
        std::array<std::pair<Vec,U>,16> seen{};
        size_t used=0;
        for(U j=0;j<count;++j)for(U i=0;i<count;++i) {
            if(!neighbor(l[j].cell,h[i].cell,filter))continue;
            U key=(l[j].key<<short_bits)|h[i].key;
            products.mark(key);++wedges;
            if(!edges.has(key))continue;
            ++passing;
            auto tri=std::pair{l[j].cell,key};
            if(std::find(seen.begin(),seen.begin()+used,tri)==seen.begin()+used)seen[used++]=tri;
            Pair partial=base^rows_delta[j]^cols_delta[i];
            for(auto s:both) {
                ++leaves;Pair z=partial^s;U u=f.u(z.l);
                if(f.f(u+G)==z.h)hits.push_back(u);
            }
        }
        triangles+=used;
        if(a+1<block_count)base=base^chart.axes[chart.inner+std::countr_zero(a+1)];
    }
    U lut[2][3][256]{},target=0;
    for(int i=0;i<n;++i) {
        target|=U(rows[i].t)<<i;
        for(int bit=0;bit<n;++bit)for(int side=0;side<2;++side)
            lut[side][bit/8][1<<(bit%8)]|=(((side?rows[i].h:rows[i].l)>>bit)&1)<<i;
    }
    for(auto& s:lut)for(auto& byte:s)for(int j=1;j<256;++j)
        if(j&(j-1))byte[j]=byte[j&(j-1)]^byte[j&-j];
    for(U u=0;u<=f.m;++u) {
        U v=(u+G)&f.m, yl=K1*(u^(u>>f.a))&f.m,yh=K1*(v^(v>>f.a))&f.m;
        U key=(left(yl)<<short_bits)|right(yh);
        true_keys.mark(key);if(!edges.has(key))throw std::runtime_error("missing true cover edge");
        U lo=K2*(yl^(yl>>f.b))&f.m,hi=K2*(yh^(yh>>f.b))&f.m,syndrome=0;
        for(int j=0;j<(n+7)/8;++j){syndrome^=lut[0][j][lo&255]^lut[1][j][hi&255];lo>>=8;hi>>=8;}
        if(syndrome==target)expected.push_back(u);
    }
    std::sort(hits.begin(),hits.end());
    if(hits!=expected||!std::binary_search(hits.begin(),hits.end(),plant))throw std::runtime_error("solution mismatch");
    std::cout<<"{\"n\":"<<n<<",\"family\":\""<<family<<"\",\"k\":"<<k<<",\"p\":"<<p<<",\"q\":"<<q
             <<",\"shared\":"<<chart.shared<<",\"key_bits\":"<<key_bits<<",\"cover\":"<<edges.size()
             <<",\"true_keys\":"<<true_keys.size()<<",\"unmasked_product\":"<<products.size()
             <<",\"wedges\":"<<wedges<<",\"triangles\":"<<triangles<<",\"passing_pairs\":"<<passing
             <<",\"leaves\":"<<leaves<<",\"solutions\":"<<hits.size()<<"}\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}

