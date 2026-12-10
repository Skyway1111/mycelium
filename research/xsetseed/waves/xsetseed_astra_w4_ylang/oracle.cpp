#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <vector>

using U = std::uint64_t;
static U low(int bits) { return bits == 64 ? ~U(0) : (U(1) << bits) - 1; }
int main(int argc, char **argv) {
    if (argc != 4) return 2;
    int n = std::atoi(argv[1]);
    if (n < 12 || n > 28) return 2;
    int a = (30*n+32)/64;
    U g = std::strtoull(argv[2],nullptr,0), m = low(n);
    std::vector<unsigned char> seen(U(1) << (n-a+2));
    U missed = 0, B = low(a) << a;
    for (U u=0; u <= m; ++u) {
        U h=(u+g)&m, y=u^(u>>a), z=h^(h>>a);
        U d=(z-y)&m;
        seen[d & (seen.size()-1)] = 1;
        if ((g==B || g==B+1) && !(u&g)) {
            U p=g^(g>>a);
            if (((p-2*(p&y))&m)!=d) ++missed;
        }
    }
    std::ofstream out(argv[3],std::ios::binary);
    out.write(reinterpret_cast<const char*>(seen.data()),seen.size());
    if (!out || missed) return 1;
    return 0;
}
