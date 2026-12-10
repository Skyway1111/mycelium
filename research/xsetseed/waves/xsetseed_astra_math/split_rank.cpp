// Lower bound the real separation rank of a Walsh sign matrix on a fixed-carry slice.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;

constexpr uint64_t K1=0xBF58476D1CE4E5B9ull, K2=0x94D049BB133111EBull;
constexpr uint64_t G=0x9E3779B97F4A7C15ull;
constexpr uint64_t fixed_base=0x6dec19a040000000ull;
constexpr uint64_t Lmask=0x723940a3958ecbbbull, Hmask=0x308fd01a60d93b6dull;
uint64_t mix(uint64_t x) {
    uint64_t y=K1*(x^(x>>30));
    return K2*(y^(y>>27));
}
unsigned f(unsigned i, unsigned j) {
    // G mod 2^15 > 2^14, and ((G>>15) mod 2^15)+1 > 2^14.
    const unsigned lo=(G%32768>16384 ? 16384 : 0)+i;
    const unsigned inc=(G%32768>16384);
    const unsigned high=(((G>>15)%32768)+inc>16384 ? 16384 : 0)+j;
    uint64_t u=fixed_base|(uint64_t(high)<<15)|lo;
    return popcount((mix(u)&Lmask)^(mix(u+G)&Hmask))&1;
}

int main(int argc,char** argv) {
    int bits=argc>1?atoi(argv[1]):14;
    if(bits<6 || bits>14)return 1;
    int N=1<<bits, words=N/64;
    vector<uint64_t> a(size_t(N)*words);
    vector<unsigned> row0(N);
    for(int j=0;j<N;++j)row0[j]=f(0,j);
    for(int i=1;i<N;++i) {
        unsigned rowbase=f(i,0)^row0[0];
        for(int j=0;j<N;++j)
            a[size_t(i)*words+j/64]|=uint64_t(f(i,j)^rowbase^row0[j])<<(j%64);
    }
    vector<uint64_t*> rows;
    for(int i=0;i<N;++i)rows.push_back(a.data()+size_t(i)*words);
    int r=0;
    for(int j=1;j<N;++j) {
        int w=j/64;
        uint64_t bit=uint64_t(1)<<(j%64);
        int h=r;
        while(h<N && !(rows[h][w]&bit))++h;
        if(h==N)continue;
        swap(rows[r],rows[h]);
        const auto pivot=rows[r++];
        for(int i=r;i<N;++i) if(rows[i][w]&bit) {
            auto dst=rows[i];
            for(int k=w;k<words;++k) dst[k]^=pivot[k];
        }
    }
    printf("{\"rows\":%d,\"columns\":%d,\"rank_F2_anchored\":%d,\"real_sign_rank_at_least\":%d}\n",N,N,r,1+r);
}

