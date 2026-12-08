// Dynamic program over the four observed interval prefix lengths.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
using Row = __uint128_t;
using W = uint64_t;
using Quad = std::array<int, 4>;
struct Basis {
  std::array<Row, 128> piv{};
  unsigned rank = 0;
  bool add(Row x) {
    while (x) {
      W h = x >> 64;
      int i = h ? 127 - std::countl_zero(h) : 63 - std::countl_zero(W(x));
      if (!piv[i]) {
        piv[i] = x;
        rank++;
        return true;
      }
      x ^= piv[i];
    }
    return false;
  }
  bool known(Row x) const {
    while (x) {
      W h = x >> 64;
      int i = h ? 127 - std::countl_zero(h) : 63 - std::countl_zero(W(x));
      if (!piv[i])
        return false;
      x ^= piv[i];
    }
    return true;
  }
};
struct Gate {
  Row a, b, c;
  Row sum() const { return a ^ b ^ c; }
};
struct Cell {
  int score = -100;
  int parent = -1;
};
struct Search {
  Quad start, stride{}, lim{};
  std::array<std::array<Gate, 64>, 4> gates{};
  std::vector<Cell> dp;
  int best = 0, best_index = 0;
  unsigned best_tail = 0;
  std::string path;
  Search(Quad s) : start(s) {
    int n = 1;
    for (int k = 3; k >= 0; k--) {
      lim[k] = 64 - start[k];
      stride[k] = n;
      n *= lim[k] + 1;
    }
    dp.resize(n);
    dp[0].score = 0;
    std::array<Row, 64> l{}, h{}, t{}, next{};
    for (int j = 0; j < 64; j++) {
      l[j] = Row(1) << j;
      h[j] = Row(1) << (j + 64);
    }
    for (int k = 0; k < 4; k++) {
      for (int i = 0; i < 64; i++) {
        t[i] = l[i] ^ h[i];
        gates[k][i] = {l[i], l[(i + 47) % 64], h[(i + 47) % 64]};
      }
      for (int i = 0; i < 64; i++) {
        next[i] = l[(i + 15) % 64] ^ t[i] ^ (i >= 21 ? t[i - 21] : 0);
        h[i] = t[(i + 36) % 64];
      }
      l = next;
    }
  }
  void visit(int k, int index, Quad pos, Basis basis) {
    if (k < 4) {
      for (int j = 0; j <= lim[k]; j++) {
        pos[k] = j;
        if (basis.rank == 128) { // No later prefix has an independent parity row.
          return;
        }
        visit(k + 1, index + j * stride[k], pos, basis);
        if (j < lim[k]) {
          auto g = gates[k][start[k] + j];
          basis.add(g.a);
          basis.add(g.b);
          basis.add(g.c);
        }
      }
      return;
    }
    auto curr = dp[index].score;
    if (curr < -20)
      return;
    Basis final = basis;
    unsigned tail = 0;
    for (int j = 0; j < 4; j++)
      if (pos[j] < lim[j]) {
        auto g = gates[j][start[j] + pos[j]];
        int credit = !basis.known(g.sum());
        int net = curr + credit - (pos[j] == 0 ? 2 : 0);
        auto &next = dp[index + stride[j]];
        if (net > next.score) {
          next.score = net;
          next.parent = j;
        }
        if (pos[j] && final.add(g.sum()))
          tail |= 1 << j;
      }
    int total = curr + std::popcount(tail);
    if (total > best) {
      best = total;
      best_index = index;
      best_tail = tail;
    }
  }
  void report() {
    visit(0, 0, {}, Basis{});
    for (int i = best_index; i;) {
      int j = dp[i].parent;
      path += '0' + j;
      i -= stride[j];
    }
    std::reverse(path.begin(), path.end());
    std::printf("exponent %d starts %d,%d,%d,%d schedule %s terminal mask %x\n", 128 - best,
                start[0], start[1], start[2], start[3], path.c_str(), best_tail);
  }
};
int main() {
  Search({32, 33, 32, 33}).report();
}
