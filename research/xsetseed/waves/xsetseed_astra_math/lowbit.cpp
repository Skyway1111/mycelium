// Exact degree and maximum Walsh correlation for folded SplitMix bit zero.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;

int main(int argc, char** argv) {
    int b = argc > 1 ? atoi(argv[1]) : 27;
    if (b < 6 || b > 27) return 1;
    const uint64_t k = 0xBF58476D1CE4E5B9ull;
    const uint32_t size = 1u << b;
    vector<int32_t> signs(size);
    vector<uint64_t> coeff(size/64);
    for (uint32_t v=0; v<size; ++v) {
        unsigned bit = ((k*v >> b)^v)&1;
        signs[v]=1-2*int(bit);
        coeff[v/64] |= uint64_t(bit)<<(v%64);
    }
    for (unsigned d=1; d<64; d*=2) {
        uint64_t mask=0;
        for (unsigned i=0; i<64; ++i) if ((i&d)==0) mask |= uint64_t(1)<<i;
        for (auto& x:coeff) x ^= (x&mask)<<d;
    }
    for (size_t d=1; d<coeff.size(); d*=2) {
        for (size_t base=0; base<coeff.size(); base+=d*2)
            for (size_t i=0; i<d; ++i) coeff[base+d+i]^=coeff[base+i];
    }
    unsigned degree=0, monomial=0;
    for (unsigned w=0; w<coeff.size(); ++w) {
        uint64_t x=coeff[w];
        while (x) {
            unsigned m=64*w+countr_zero(x);
            unsigned d=popcount(m);
            if (d>degree) { degree=d; monomial=m; }
            x&=x-1;
        }
    }
    for (uint32_t d=1; d<size; d*=2) {
        for (uint32_t base=0; base<size; base+=2*d)
            for (uint32_t i=0; i<d; ++i) {
                auto a=signs[base+i], h=signs[base+d+i];
                signs[base+i]=a+h;
                signs[base+d+i]=a-h;
            }
    }
    uint32_t best=0;
    for (uint32_t v=1; v<size; ++v)
        if (abs(signs[v])>abs(signs[best])) best=v;
    uint64_t vm = uint64_t(size)|best;
    uint64_t um = vm^(vm<<30);
    printf("{\"shift\":%d,\"degree\":%u,\"witness_v_monomial\":\"0x%x\",\"Walsh\":%d,\"denominator\":%u,\"v_mask\":\"0x%llx\",\"u_mask_for_a30\":\"0x%llx\"}\n",b,degree,monomial,signs[best],size,(unsigned long long)vm,(unsigned long long)um);
}

