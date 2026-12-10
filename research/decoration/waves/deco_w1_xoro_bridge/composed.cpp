// Finite witnesses of nonlinearity and full affine span for the native seeded map.
#define main minecraft_reference_main
#include "../../ref/worldtodecoration.cpp"
#undef main
#include <array>
#include <bit>
#include <cassert>
#include <random>
using W = uint64_t;
using Wide = __uint128_t;

struct Witness {
  Wide origin = 0;
  bool started = false;
  int rank = 0, accepted = 0;
  std::array<Wide, 128> basis{};
  void add(Wide x) {
    ++accepted;
    if (!started) {
      origin = x;
      started = true;
      return;
    }
    x ^= origin;
    while (x) {
      W high = x >> 64;
      int i = high ? 127 - std::countl_zero(high) : 63 - std::countl_zero(W(x));
      if (!basis[i]) {
        basis[i] = x;
        ++rank;
        return;
      }
      x ^= basis[i];
    }
  }
};

struct Obs {
  W l, h, a, b;
};
Obs get(W seed) {
  Xoroshiro128PlusPlus rng;
  rng.xSetSeed(seed);
  W l = rng.lo, h = rng.hi, a = W(rng.nextLongJ()) | 1, b = W(rng.nextLongJ()) | 1;
  return {l, h, a, b};
}
int first(Obs p) { return int((p.a >> 1) & 1) | (int((p.b >> 1) & 1) << 1); }

int main() {
  std::mt19937_64 rng(98375921);
  std::array<W, 3> influences{};
  for (int j = 5; j < 64; j++) {
    for (int t = 0; t < 128; t++) {
      W s = rng() & ~W(31);
      int d = first(get(s)) ^ first(get(s ^ (W(1) << j)));
      for (int k = 1; k <= 3; k++)
        if (std::popcount(unsigned(d & k)) & 1)
          influences[k - 1] |= W(1) << j;
    }
  }
  for (W v : influences)
    assert(v == ~W(31));
  std::cout << "all 59 single-bit influences witnessed in each projected output\n";
  std::array<bool, 3> certificate{};
  // Differences over a 20-dimensional cube, keeping the same low five seed bits.
  for (int t = 0; t < 32; t++) {
    W base = rng() & ~((W(1) << 25) - 1);
    int total = 0;
    for (W i = 0; i < (1 << 20); i++)
      total ^= first(get(base | (i << 5)));
    for (int k = 1; k <= 3; k++)
      if (!certificate[k - 1] && (std::popcount(unsigned(total & k)) & 1)) {
        certificate[k - 1] = true;
        std::cout << "degree >=20 mask " << k << " base " << std::hex << base << std::dec << "\n";
      }
    if (certificate[0] && certificate[1] && certificate[2])
      break;
  }
  assert(certificate[0] && certificate[1] && certificate[2]);
  for (auto [x, z] : {std::pair{1, 0}, std::pair{0, 1}, std::pair{1, 1}}) {
    Witness w;
    int target = (16 * (x * get(0).a + z * get(0).b)) & 4095;
    for (int i = 0; i < 200000 && w.rank < 128; i++) {
      W s = rng() & ~W(31);
      auto p = get(s);
      if (((s ^ (16 * (x * p.a + z * p.b))) & 4095) == W(target))
        w.add(Wide(p.h) << 64 | p.l);
    }
    assert(w.rank == 128);
    std::cout << "low12 target " << target << " chunk " << x << "," << z << " witnesses "
              << w.accepted << " affine rank " << w.rank << "\n";
  }
}
