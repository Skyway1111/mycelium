// Rank of the transition projected onto each side of a balanced carry-cut join.
#define main minecraft_reference_main
#include "../../ref/worldtodecoration.cpp"
#undef main
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <set>
#include <utility>
using W = uint64_t;
using Row = __uint128_t;
using Pair = std::pair<W, W>;

struct Basis {
  std::array<Row, 128> pivot{};
  unsigned count = 0;
  void add(Row x) {
    while (x) {
      W high = x >> 64;
      int i = high ? 127 - std::countl_zero(high) : 63 - std::countl_zero(W(x));
      if (!pivot[i]) {
        pivot[i] = x;
        ++count;
        break;
      }
      x ^= pivot[i];
    }
  }
};

std::array<Row, 128> transition() {
  std::array<Row, 128> rows{};
  for (int j = 0; j < 128; j++) {
    W l = j < 64 ? W(1) << j : 0, h = j >= 64 ? W(1) << (j - 64) : 0;
    Xoroshiro128PlusPlus rng;
    rng.lo = l;
    rng.hi = h;
    rng.next64();
    W a = rng.lo, b = rng.hi;
    for (int i = 0; i < 64; i++) {
      if ((a >> i) & 1)
        rows[i] |= Row(1) << j;
      if ((b >> i) & 1)
        rows[64 + i] |= Row(1) << j;
    }
  }
  return rows;
}

int cross_rank(W input_side, W output_side, const std::array<Row, 128> &rows) {
  Row mask = Row(~input_side) << 64 | ~input_side;
  Basis basis;
  for (int i = 0; i < 64; i++)
    if ((output_side >> i) & 1) {
      basis.add(rows[i] & mask);
      basis.add(rows[64 + i] & mask);
    }
  return basis.count;
}

void audit(const char *name, const std::set<Pair> &cuts) {
  auto rows = transition();
  int best = 65, rl = 0, rr = 0, wire_best = 129;
  W a = 0, b = 0;
  for (auto [left, right] : cuts) {
    int l = cross_rank(left, right, rows), r = cross_rank(~left, ~right, rows);
    int imported =
        std::popcount(left & ~std::rotl(left, 17)) + std::popcount(right & ~std::rotl(right, 17));
    wire_best = std::min(wire_best, std::max(l, r) + imported);
    if (std::max(l, r) < best) {
      best = std::max(l, r);
      rl = l;
      rr = r;
      a = left;
      b = right;
    }
  }
  std::printf("%s %zu cuts, min max local log2 >= %d, ranks %d/%d, masks %016llx/%016llx, with "
              "imported wires >= %d\n",
              name, cuts.size(), best, rl, rr, (unsigned long long)a, (unsigned long long)b,
              wire_best);
}

int main() {
  std::set<Pair> aligned, offset, double_arcs;
  W half = 0xffffffffULL;
  for (int i = 0; i < 64; i++)
    for (int j = 0; j < 64; j++) {
      W a = std::rotl(half, i), b = std::rotl(half, j);
      if (i == j)
        aligned.emplace(a, b);
      offset.emplace(a, b);
    }
  for (int i = 0; i < 64; i++)
    for (int len = 1; len < 32; len++)
      for (int gap = 1; gap < 32; gap++) {
        W m = ((W(1) << len) - 1) | (((W(1) << (32 - len)) - 1) << (len + gap));
        W a = std::rotl(m, i);
        double_arcs.emplace(a, a);
      }
  audit("one arc aligned", aligned);
  audit("one arc independent phases", offset);
  audit("two arcs aligned", double_arcs);
}
