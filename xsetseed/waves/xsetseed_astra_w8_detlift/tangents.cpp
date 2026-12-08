#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <vector>

// Count all directed same-fiber pairs. A fixed output difference then has
// count 2^n p_d. Iterate unordered pairs inside each fiber and count twice.
uint64_t energy(int n, int j, int k, uint32_t multiplier) {
    const uint32_t order = 1U << n, mask = order - 1, size = 1U << k;
    const uint32_t low = (1U << j) - 1;
    std::vector<uint32_t> freq(order >> j), x(size);
    for (uint32_t f = 0; f < order / size; ++f) {
        const uint32_t base = (f & low) | ((f & ~low) << k);
        for (uint32_t i = 0; i < size; ++i)
            x[i] = (multiplier * (base | (i << j)) & mask) >> j;
        for (uint32_t i = 1; i < size; ++i)
            for (uint32_t l = 0; l < i; ++l)
                freq[x[i] ^ x[l]] += 2;
    }
    if (freq.front() || std::accumulate(freq.begin(), freq.end(), uint64_t{}) !=
                            uint64_t(order) * (size - 1)) std::abort();
    uint64_t result = 0;
    for (uint64_t f : freq) result += f * f;
    return result;
}

int main(int argc, char** argv) {
    int last = argc >= 2 ? std::atoi(argv[1]) : 24;
    if (last < 12 || last > 24) return 2;
    std::cout << "n k last_one_copy_start low_energy middle_energy top_energy\n";
    for (int n = 12; n <= last; ++n) {
        const int a = (30*n+32)/64, b = (27*n+32)/64, k = std::max(1,(a+2)/4);
        const uint64_t order = uint64_t{1} << n, size = uint64_t{1} << k;
        const uint32_t multiplier = 0x133111ebU;  // Last mixer multiplier, reduced.
        const int mid = 2*b-k;
        const uint64_t top = energy(n,n-k,k,multiplier);
        if (top != order*order*(size-1)) std::abort();
        std::cout << n << ' ' << k << ' ' << mid << ' ' << energy(n,0,k,multiplier)
                  << ' ' << energy(n,mid,k,multiplier) << ' ' << top << '\n';
    }
}
