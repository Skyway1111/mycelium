#include <bit>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

// Reads a matrix as n packed rows. Explicitly count all projected strings and
// inequivalent futures of the affine graph at a midpoint cut.
int main() {
    int n;
    std::uint32_t cut;
    while (std::cin >> n >> cut) {
        if (n < 2 || n > 24 || 2*std::popcount(cut)!=n || cut >= (1u<<n)) return 2;
        std::vector<std::uint32_t> columns(n), prefix_change(n), state_change(n);
        for (int i=0;i<n;++i) {
            std::uint32_t row;
            if (!(std::cin >> row)) return 2;
            for (int j=0;j<n;++j) columns[j] |= ((row>>j)&1)<<i;
        }
        auto pack = [cut](std::uint32_t x) {
            std::uint32_t z=0, bits=cut;
            for (int i=0;bits;++i) {
                auto b=bits & -bits;
                if (x&b) z |= 1u<<i;
                bits ^= b;
            }
            return z;
        };
        for (int j=0;j<n;++j) {
            prefix_change[j] = pack(1u<<j) | (pack(columns[j])<<(n/2));
            state_change[j] = (columns[j]&cut) ^ ((cut>>j&1) ? columns[j] : 0);
        }
        using Clock=std::chrono::steady_clock;
        auto begin=Clock::now();
        unsigned N=1u<<n;
        std::vector<bool> prefixes(N),states(N);
        unsigned x=0,z=0;
        prefixes[0]=states[0]=true;
        for (unsigned i=1;i<N;++i) {
            unsigned j=std::countr_zero(i);
            x^=prefix_change[j]; z^=state_change[j];
            prefixes[x]=true; states[z]=true;
        }
        unsigned count=0, classes=0;
        for (bool b:prefixes) count+=b;
        for (bool b:states) classes+=b;
        std::cout << n << ' ' << cut << ' ' << count << ' ' << classes << ' '
                  << std::chrono::duration<double>(Clock::now()-begin).count() << '\n';
    }
}
