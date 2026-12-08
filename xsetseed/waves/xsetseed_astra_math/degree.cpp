// Evaluate full-width affine-cube derivatives in constant auxiliary space.
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
constexpr uint64_t K1=0xBF58476D1CE4E5B9ull, K2=0x94D049BB133111EBull;
constexpr uint64_t G=0x9E3779B97F4A7C15ull;
constexpr uint64_t odd_inverse(uint64_t k) {
    uint64_t x=1;
    for (int i=0;i<6;++i) x*=2-k*x;
    return x;
}
uint64_t inverse(uint64_t x) {
    x*=odd_inverse(K2); x^=x>>27; x^=x>>54;
    x*=odd_inverse(K1); x^=x>>30; return x^(x>>60);
}
uint64_t mix(uint64_t x) {
    x=(x^(x>>30))*K1;return (x^(x>>27))*K2;
}
int main(int argc,char**argv) {
    int d=argc>1?atoi(argv[1]):28;
    if (d<1||d>32) return 1;
    uint64_t n=uint64_t(1)<<d;uint64_t state=0xf35ec84760000000ull;
    for (unsigned i=0;i<16;++i) {
        state=mix(state+G);
        uint64_t base=state&~(n-1),z=0;
        for (uint64_t j=0;j<n;++j) z^=inverse(base|j);
        if(z&1) {
            printf("{\"dimensions\":%d,\"free_bits\":\"lowest\",\"base\":\"0x%016llx\",\"inverse_XOR_sum\":\"0x%016llx\"}\n",d,(unsigned long long)base,(unsigned long long)z);
            return 0;
        }
    }
    return 2;
}

