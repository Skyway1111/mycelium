#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using U = uint64_t;
using Wide = __uint128_t;
constexpr U K1 = 0xbf58476d1ce4e5b9ULL, native = 0x94d049bb133111ebULL;
constexpr U stride = 0x9e3779b97f4a7c15ULL, seed = 0x61b984c9b31eec45ULL;

U mask(int n) { return n == 64 ? ~U(0) : (U(1) << n) - 1; }
U mix(U x) {
    x = (x ^ (x >> 30)) * K1;
    x = (x ^ (x >> 27)) * native;
    return x ^ (x >> 31);
}
std::string decimal(Wide x) {
    if (x < 10) return std::string(1, '0' + unsigned(x));
    return decimal(x / 10) + char('0' + unsigned(x % 10));
}

std::vector<U> words(int n, int b, int width, int freeBits, U y, U k) {
    std::vector<U> points;
    U fixed = y & ~(mask(freeBits) << width);
    for (U z = 0; z <= mask(freeBits); ++z) {
        U v = fixed | (z << width);
        points.push_back(((v ^ (v >> b)) * k) & mask(n));
    }
    return points;
}
Wide differences(const std::vector<U>& x) {
    std::vector<U> pairs;
    pairs.reserve(x.size() * (x.size() - 1) / 2);
    for (size_t i = 0; i < x.size(); ++i)
        for (size_t j = 0; j < i; ++j) pairs.push_back(x[i] ^ x[j]);
    std::sort(pairs.begin(), pairs.end());
    Wide e = Wide(x.size()) * x.size();
    for (size_t i = 0; i < pairs.size();) {
        size_t j = i + 1;
        while (j < pairs.size() && pairs[j] == pairs[i]) ++j;
        e += Wide(4) * (j - i) * (j - i);
        i = j;
    }
    return e;
}
Wide dual(const std::vector<U>& x, int n) {
    std::vector<int32_t> f(size_t(1) << n);
    for (U v : x) f[v] = 1;
    for (size_t h = 1; h < f.size(); h *= 2)
        for (size_t i = 0; i < f.size(); i += 2*h)
            for (size_t j = i; j < i+h; ++j) {
                int32_t u = f[j], v = f[j+h];
                f[j] = u + v;
                f[j+h] = u - v;
            }
    Wide fourth = 0;
    for (int32_t t : f) {
        U sq = int64_t(t) * t;
        fourth += Wide(sq) * sq;
    }
    assert((fourth & mask(n)) == 0);
    return fourth >> n;
}
int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) return 2;
    int n = std::stoi(argv[1]);
    if ((n < 12 || n > 28) && n != 64) return 2;
    int a = (30*n+32)/64, b = (27*n+32)/64, q = (n-a)/2, p = n-q;
    U u = seed & mask(n), uh = (u + stride) & mask(n);
    U yl = ((u ^ (u >> a)) * K1) & mask(n), yh = ((uh ^ (uh >> a)) * K1) & mask(n);
    for (int family = 0; family < 4; ++family) {
        U k = native;
        if (family == 1) k = mix(seed+n) | (U(1) << (n-1)) | 1;
        if (family == 2) {
            // Maximize energy loss on a small long-side slice over reproducible candidates.
            Wide best = ~Wide(0);
            for (int i = 0; i < 96; ++i) {
                U trial = mix(seed + 1024*n+i) | (U(1) << (n-1)) | 1;
                Wide e = differences(words(n,b,p,std::min(6,n-p),yl,trial));
                if (e < best) { best = e; k = trial; }
            }
        }
        if (family == 3) k = 0xd1b54a32d192ed03ULL;
        k &= mask(n);
        int dl = n == 64 ? 12 : n-p, dh = n == 64 ? 12 : n-q;
        if (n == 64 && argc == 3) dl = dh = std::stoi(argv[2]);
        if (dl < 1 || dl > n-p || dh < 1 || dh > n-q || (n == 64 && dl > 12)) return 2;
        auto l = words(n,b,p,dl,yl,k), h = words(n,b,q,dh,yh,k);
        Wide el = differences(l), eh = n == 64 ? differences(h) : dual(h,n);
        if (n <= 16) { assert(el == dual(l,n)); assert(eh == differences(h)); }
        std::cout << n << ',' << p << ',' << q << ',' << dl << ',' << dh << ','
                  << family << ',' << k << ',' << yl << ',' << yh << ','
                  << decimal(el) << ',' << decimal(eh) << '\n';
    }
}
