// Exact Padded Circular-Interval Lifter (Asymmetric Wx, Wy, Wz + optional 0.5-cell alias & 1-y mirror)
// Input spec lines: oct_idx  xo_hat ex  yo_hat ey  zo_hat ez  flags
//   flags bit 0 (1): mirror_y (allow yo or 1-yo)
//   flags bit 1 (2): alias_xz (allow xo or xo+0.5, zo or zo+0.5)
// Usage: lifter <spec.txt> <out.bin> [Wx=15] [Wy=0] [Wz=15]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>
#include <unordered_set>
#include <chrono>

using u64 = uint64_t;
using u128 = __uint128_t;

static inline u64 rotl64(u64 x, int k) { return (x << k) | (x >> (64 - k)); }
struct Fork { u64 lo, hi; };

static inline Fork xrsr_step(Fork f) {
    u64 h1 = f.hi ^ f.lo;
    return { rotl64(f.lo, 49) ^ h1 ^ (h1 << 21), rotl64(h1, 28) };
}

static const Fork HASH_OCT[13] = {
    {0xb198de63a8012672ULL, 0x7b84cad43ef7b5a8ULL}, // -12
    {0x0fd787bfbc403ec3ULL, 0x74a4a31ca21b48b8ULL}, // -11
    {0x36d326eed40efeb2ULL, 0x5be9ce18223c636aULL}, // -10
    {0x082fe255f8be6631ULL, 0x4e96119e22dedc81ULL}, // -9
    {0x0ef68ec68504005eULL, 0x48b6bf93a2789640ULL}, // -8
    {0xf11268128982754fULL, 0x257a1d670430b0aaULL}, // -7
    {0xe51c98ce7d1de664ULL, 0x5f9478a733040c45ULL}, // -6
    {0x6d7b49e7e429850aULL, 0x2e3063c622a24777ULL}, // -5
    {0xbd90d5377ba1b762ULL, 0xc07317d419a7548dULL}, // -4
    {0x53d39c6752dac858ULL, 0xbcd1c5a80ab65b3eULL}, // -3
    {0xb4a24d7a84e7677bULL, 0x023ff9668e89b5c4ULL}, // -2
    {0xdffa22b534c5f608ULL, 0xb9b67517d3665ca9ULL}, // -1
    {0xd50708086cef4d7cULL, 0x6e1651ecc7f43309ULL}, //  0
};

struct Interval { uint32_t lo, d; };

struct WinSol {
    uint32_t a, b, c; // W-1 bits each (or W-2 if drop_top)
    uint8_t tx;       // top bit XOR (only used if !drop_top)
    bool operator==(const WinSol &o) const { return a==o.a && b==o.b && c==o.c && tx==o.tx; }
};
struct WinSolHash {
    size_t operator()(const WinSol &s) const {
        u64 v = ((u64)s.a << 40) ^ ((u64)s.b << 20) ^ ((u64)s.c << 1) ^ s.tx;
        return std::hash<u64>{}(v);
    }
};

static std::vector<WinSol> lift_window(const std::vector<Fork> &masks,
                                       const std::vector<std::vector<Interval>> &ivs,
                                       int W, size_t max_states = 4000000) {
    if (W <= 0) return {{0, 0, 0, 0}};
    int L = (int)masks.size();
    uint32_t maskW = (1u << W) - 1u;
    std::vector<uint32_t> mA(L), mB(L), mC(L);
    for (int l = 0; l < L; l++) {
        mA[l] = (uint32_t)((masks[l].lo >> (56 - W)) & maskW);
        mB[l] = (uint32_t)((masks[l].lo >> (39 - W)) & maskW);
        mC[l] = (uint32_t)((masks[l].hi >> (39 - W)) & maskW);
    }
    struct St { uint32_t a, b, c; };
    std::vector<St> cur = {{0, 0, 0}}, nxt;
    for (int j = 0; j < W; j++) {
        uint32_t mj = (1u << (j + 1)) - 1u;
        nxt.clear();
        for (const auto &s : cur) {
            for (uint32_t da = 0; da < 2; da++) {
                uint32_t na = s.a | (da << j);
                for (uint32_t db = 0; db < 2; db++) {
                    uint32_t nb = s.b | (db << j);
                    for (uint32_t dc = 0; dc < 2; dc++) {
                        uint32_t nc = s.c | (dc << j);
                        bool ok = true;
                        for (int l = 0; l < L; l++) {
                            uint32_t al = na ^ (mA[l] & mj);
                            uint32_t bl = nb ^ (mB[l] & mj);
                            uint32_t cl = nc ^ (mC[l] & mj);
                            uint32_t sum = (al + bl + cl) & mj;
                            bool oct_ok = false;
                            for (const auto &iv : ivs[l]) {
                                if (iv.d >= mj) { oct_ok = true; break; }
                                uint32_t base = (sum - iv.lo) & mj;
                                if (base <= iv.d || ((base + 1u) & mj) <= iv.d || ((base + 2u) & mj) <= iv.d) {
                                    oct_ok = true; break;
                                }
                            }
                            if (!oct_ok) { ok = false; break; }
                        }
                        if (ok) nxt.push_back({na, nb, nc});
                    }
                }
            }
            if (nxt.size() > max_states) {
                fprintf(stderr, "lift_window overflow (>%zu states at bit %d/%d)\n", max_states, j, W);
                return {};
            }
        }
        cur.swap(nxt);
    }
    uint32_t mlo = (1u << (W - 1)) - 1u;
    std::unordered_set<WinSol, WinSolHash> uniq;
    for (const auto &s : cur) {
        uint8_t tx = (uint8_t)(((s.a >> (W-1)) ^ (s.b >> (W-1)) ^ (s.c >> (W-1))) & 1u);
        uniq.insert({s.a & mlo, s.b & mlo, s.c & mlo, tx});
    }
    return std::vector<WinSol>(uniq.begin(), uniq.end());
}

static void build_linear_steps(u128 LV[3][2][64]) {
    for (int i = 0; i < 64; i++) {
        LV[0][0][i] = (u128)1 << i;
        LV[0][1][i] = (u128)1 << (64 + i);
    }
    for (int step = 0; step < 2; step++) {
        u128 h[64];
        for (int i = 0; i < 64; i++) h[i] = LV[step][0][i] ^ LV[step][1][i];
        for (int i = 0; i < 64; i++) {
            u128 rot49 = LV[step][0][(i + 64 - 49) & 63];
            u128 sh21  = (i >= 21) ? h[i - 21] : (u128)0;
            LV[step+1][0][i] = rot49 ^ h[i] ^ sh21;
            LV[step+1][1][i] = h[(i + 64 - 28) & 63];
        }
    }
}

struct AffineResult {
    int free_bits;
    std::vector<Fork> bases;
    std::vector<Fork> null_basis;
};

static AffineResult solve_gf2_asym(const std::vector<WinSol> s_list[3], const int Ws[3]) {
    u128 LV[3][2][64];
    build_linear_steps(LV);

    std::vector<u128> rows;
    int block_off[3], block_len[3];
    for (int k = 0; k < 3; k++) {
        block_off[k] = (int)rows.size();
        int W = Ws[k];
        if (W > 0) {
            for (int j = 0; j < W - 1; j++) rows.push_back(LV[k][0][56 - W + j]);
            for (int j = 0; j < W - 1; j++) rows.push_back(LV[k][0][39 - W + j]);
            for (int j = 0; j < W - 1; j++) rows.push_back(LV[k][1][39 - W + j]);
            rows.push_back(LV[k][0][55] ^ LV[k][0][38] ^ LV[k][1][38]);
        }
        block_len[k] = (int)rows.size() - block_off[k];
    }
    int n_rows = (int)rows.size();
    struct Bit256 { u64 w[4]; };
    auto bit_set = [](Bit256 &b, int i) { b.w[i>>6] |= 1ULL << (i&63); };
    auto bit_xor = [](Bit256 &a, const Bit256 &b) { for (int k=0;k<4;k++) a.w[k] ^= b.w[k]; };
    auto bit_dot = [](const Bit256 &a, const Bit256 &b) -> int {
        int s = 0; for (int k=0;k<4;k++) s ^= __builtin_parityll(a.w[k] & b.w[k]); return s;
    };

    int piv_col[128]; u128 piv_row[128]; Bit256 piv_expr[128];
    memset(piv_col, -1, sizeof(piv_col));
    std::vector<Bit256> constraints;
    for (int i = 0; i < n_rows; i++) {
        u128 x = rows[i]; Bit256 expr = {{0,0,0,0}}; bit_set(expr, i);
        for (int col = 127; col >= 0; col--) {
            if (!((x >> col) & 1)) continue;
            if (piv_col[col] != -1) { x ^= piv_row[col]; bit_xor(expr, piv_expr[col]); }
            else { piv_col[col] = i; piv_row[col] = x; piv_expr[col] = expr; break; }
        }
        if (x == 0) constraints.push_back(expr);
    }
    for (int col = 0; col < 128; col++) {
        if (piv_col[col] == -1) continue;
        for (int hi = col + 1; hi < 128; hi++) {
            if (piv_col[hi] != -1 && ((piv_row[hi] >> col) & 1)) {
                piv_row[hi] ^= piv_row[col]; bit_xor(piv_expr[hi], piv_expr[col]);
            }
        }
    }
    AffineResult res;
    for (int col = 0; col < 128; col++) {
        if (piv_col[col] != -1) continue;
        u128 v = (u128)1 << col;
        for (int p = 0; p < 128; p++)
            if (piv_col[p] != -1 && ((piv_row[p] >> col) & 1)) v |= (u128)1 << p;
        res.null_basis.push_back({(u64)v, (u64)(v >> 64)});
    }
    res.free_bits = (int)res.null_basis.size();

    auto uses_block2 = [&](const Bit256 &c) {
        for (int i = block_off[2]; i < n_rows; i++)
            if ((c.w[i>>6] >> (i&63)) & 1) return true;
        return false;
    };
    std::vector<Bit256> c01, c012;
    for (const auto &c : constraints) { if (uses_block2(c)) c012.push_back(c); else c01.push_back(c); }

    auto pack_sol = [&](const WinSol &s, int k) {
        Bit256 v = {{0,0,0,0}};
        int W = Ws[k]; if (W <= 0) return v;
        int idx = block_off[k];
        for (int j = 0; j < W - 1; j++, idx++) if ((s.a >> j) & 1) bit_set(v, idx);
        for (int j = 0; j < W - 1; j++, idx++) if ((s.b >> j) & 1) bit_set(v, idx);
        for (int j = 0; j < W - 1; j++, idx++) if ((s.c >> j) & 1) bit_set(v, idx);
        if (s.tx) bit_set(v, idx);
        return v;
    };

    std::vector<Bit256> v0s, v1s, v2s;
    for (const auto &s : s_list[0]) v0s.push_back(pack_sol(s, 0));
    for (const auto &s : s_list[1]) v1s.push_back(pack_sol(s, 1));
    for (const auto &s : s_list[2]) v2s.push_back(pack_sol(s, 2));

    std::vector<Bit256> p01;
    for (const auto &v0 : v0s) for (const auto &v1 : v1s) {
        Bit256 v = v0; bit_xor(v, v1);
        bool ok = true;
        for (const auto &c : c01) if (bit_dot(v, c)) { ok = false; break; }
        if (ok) p01.push_back(v);
    }
    for (const auto &v01 : p01) for (const auto &v2 : v2s) {
        Bit256 v = v01; bit_xor(v, v2);
        bool ok = true;
        for (const auto &c : c012) if (bit_dot(v, c)) { ok = false; break; }
        if (!ok) continue;
        u128 x0 = 0;
        for (int col = 0; col < 128; col++)
            if (piv_col[col] != -1 && bit_dot(v, piv_expr[col])) x0 |= (u128)1 << col;
        res.bases.push_back({(u64)x0, (u64)(x0 >> 64)});
    }
    return res;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <intervals.txt> <out.bin> [Wx=13] [Wy=13] [Wz=13]\n", argv[0]);
        return 1;
    }
    int Ws[3] = {13, 13, 13};
    if (argc > 3) Ws[0] = Ws[1] = Ws[2] = atoi(argv[3]);
    if (argc > 4) Ws[1] = atoi(argv[4]);
    if (argc > 5) Ws[2] = atoi(argv[5]);

    struct OctObs { int oct_idx; double xh, ex, yh, ey, zh, ez; int flags; };
    std::vector<OctObs> obs;
    FILE *fi = fopen(argv[1], "r");
    if (!fi) { perror("fopen input"); return 1; }
    OctObs o;
    while (fscanf(fi, "%d %lf %lf %lf %lf %lf %lf %d",
                  &o.oct_idx, &o.xh, &o.ex, &o.yh, &o.ey, &o.zh, &o.ez, &o.flags) == 8) {
        obs.push_back(o);
    }
    fclose(fi);
    int L = (int)obs.size();
    printf("Loaded %d octave specs, lifting with W=(%d, %d, %d)\n", L, Ws[0], Ws[1], Ws[2]);

    std::vector<Fork> m0(L), m1(L), m2(L);
    std::vector<std::vector<Interval>> iv0(L), iv1(L), iv2(L);
    auto make_iv = [](double center, double half_w, int W, bool mirror, bool alias_half) {
        std::vector<Interval> out;
        if (W <= 0) return out;
        uint32_t maskW = (1u << W) - 1u;
        double scaleW = (double)(1u << W);
        auto add_one = [&](double c) {
            if (half_w >= 0.5) { out.push_back({0, maskW}); return; }
            double lo_f = fmod(c - half_w + 10.0, 1.0);
            double hi_f = fmod(c + half_w + 10.0, 1.0);
            uint32_t lo_i = ((uint32_t)floor(lo_f * scaleW)) & maskW;
            uint32_t hi_i = ((uint32_t)floor(hi_f * scaleW)) & maskW;
            uint32_t d = (hi_i - lo_i) & maskW;
            out.push_back({lo_i, d});
        };
        add_one(center);
        if (mirror) add_one(fmod(1.0 - center + 10.0, 1.0));
        if (alias_half) add_one(fmod(center + 0.5 + 10.0, 1.0));
        return out;
    };

    for (int l = 0; l < L; l++) {
        m0[l] = HASH_OCT[obs[l].oct_idx + 12];
        m1[l] = xrsr_step(m0[l]);
        m2[l] = xrsr_step(m1[l]);
        bool my = (obs[l].flags & 1) != 0;
        bool ah = (obs[l].flags & 2) != 0;
        iv0[l] = make_iv(obs[l].xh, obs[l].ex, Ws[0], false, ah);
        iv1[l] = make_iv(obs[l].yh, obs[l].ey, Ws[1], my, false);
        iv2[l] = make_iv(obs[l].zh, obs[l].ez, Ws[2], false, ah);
    }

    auto t0 = std::chrono::steady_clock::now();
    std::vector<WinSol> s_list[3];
    s_list[0] = lift_window(m0, iv0, Ws[0]);
    s_list[1] = lift_window(m1, iv1, Ws[1]);
    s_list[2] = lift_window(m2, iv2, Ws[2]);
    printf("Window lifts: |s0|=%zu |s1|=%zu |s2|=%zu\n", s_list[0].size(), s_list[1].size(), s_list[2].size());
    AffineResult ar = solve_gf2_asym(s_list, Ws);
    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    double log2_tot = (ar.bases.empty() ? -1.0 : log2((double)ar.bases.size()) + ar.free_bits);
    printf("GF(2) intersection in %.3fs: %zu bases x 2^%d = 2^%.2f total fork candidates\n",
           dt, ar.bases.size(), ar.free_bits, log2_tot);

    FILE *fo = fopen(argv[2], "wb");
    if (!fo) { perror("fopen out"); return 1; }
    int32_t hdr[4] = {L, ar.free_bits, (int32_t)ar.bases.size(), Ws[0]};
    fwrite(hdr, sizeof(int32_t), 4, fo);
    for (int l = 0; l < L; l++) {
        int32_t oi = obs[l].oct_idx, fl = obs[l].flags;
        double vals[6] = {obs[l].xh, obs[l].ex, obs[l].yh, obs[l].ey, obs[l].zh, obs[l].ez};
        fwrite(&oi, 4, 1, fo); fwrite(&fl, 4, 1, fo); fwrite(vals, sizeof(double), 6, fo);
    }
    for (const auto &b : ar.null_basis) { fwrite(&b.lo, 8, 1, fo); fwrite(&b.hi, 8, 1, fo); }
    for (const auto &b : ar.bases)      { fwrite(&b.lo, 8, 1, fo); fwrite(&b.hi, 8, 1, fo); }
    fclose(fo);
    return 0;
}
