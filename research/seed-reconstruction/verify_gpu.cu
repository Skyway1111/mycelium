// RTX 5080 Two-Pass Fork Verifier:
//   Pass 1 (k_filter_offsets): Gray-code 128-bit affine enumeration + exact 64-bit (xo, yo, zo) interval filter
//                              (supports mirror_y AND 0.5-cell alias_xz!)
//   Pass 2 (k_check_perm):     Zero-divergence Fisher-Yates permutation table check in SMEM:
//                              Mode 1 (vtx):  check fitted vertex (a, b, c)
//                              Mode 2 (corr): ZERO-FIT direct Pearson correlation against raw terrain/biome samples!
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <chrono>

using u64 = unsigned long long;
using u32 = unsigned int;

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

struct Fork { u64 lo, hi; };

static const Fork HOST_HASH_OCT[13] = {
    {0xb198de63a8012672ULL, 0x7b84cad43ef7b5a8ULL},
    {0x0fd787bfbc403ec3ULL, 0x74a4a31ca21b48b8ULL},
    {0x36d326eed40efeb2ULL, 0x5be9ce18223c636aULL},
    {0x082fe255f8be6631ULL, 0x4e96119e22dedc81ULL},
    {0x0ef68ec68504005eULL, 0x48b6bf93a2789640ULL},
    {0xf11268128982754fULL, 0x257a1d670430b0aaULL},
    {0xe51c98ce7d1de664ULL, 0x5f9478a733040c45ULL},
    {0x6d7b49e7e429850aULL, 0x2e3063c622a24777ULL},
    {0xbd90d5377ba1b762ULL, 0xc07317d419a7548dULL},
    {0x53d39c6752dac858ULL, 0xbcd1c5a80ab65b3eULL},
    {0xb4a24d7a84e7677bULL, 0x023ff9668e89b5c4ULL},
    {0xdffa22b534c5f608ULL, 0xb9b67517d3665ca9ULL},
    {0xd50708086cef4d7cULL, 0x6e1651ecc7f43309ULL},
};

struct OctCheck {
    u64 mlo, mhi;
    u64 x_lo0, x_w0, x_lo1, x_w1; // x_lo1 for optional +0.5 alias
    u64 y_lo0, y_w0, y_lo1, y_w1; // y_lo1 for optional 1-fy mirror
    u64 z_lo0, z_w0, z_lo1, z_w1; // z_lo1 for optional +0.5 alias
};

struct VtxCheck { int dx, dz; float a, b, c, tol2; };
struct CorrPt   { float x, z, target; };

__constant__ OctCheck d_octs[12];
__constant__ Fork d_basis[48];
__constant__ u64 d_perm_mlo, d_perm_mhi;
__constant__ double d_perm_lac;
__constant__ VtxCheck d_vtx[32];
__constant__ int d_n_vtx;
__constant__ CorrPt d_pts[128];
__constant__ int d_n_pts;
__constant__ float d_corr_thresh;

__device__ __forceinline__ u64 rotl64(u64 x, int k) { return (x << k) | (x >> (64 - k)); }

__device__ __forceinline__ u64 xrsr_next_dev(u64 &l, u64 &h) {
    u64 r = rotl64(l + h, 17) + l;
    u64 h1 = h ^ l;
    l = rotl64(l, 49) ^ h1 ^ (h1 << 21);
    h = rotl64(h1, 28);
    return r;
}

__device__ __forceinline__ u32 xrsr_next_int_dev(u64 &l, u64 &h, u32 bound) {
    u64 b = bound;
    u64 r = (u32)xrsr_next_dev(l, h);
    u64 m = r * b;
    u32 n = (u32)m;
    if (n < bound) {
        u32 j = (0u - bound) % bound;
        while (n < j) {
            r = (u32)xrsr_next_dev(l, h);
            m = r * b;
            n = (u32)m;
        }
    }
    return (u32)(m >> 32);
}

static constexpr u64 MASK45 = (1ULL << 45) - 1ULL;

template<int INNER_BITS>
__global__ void k_filter_offsets(const Fork * __restrict__ bases, u64 total_outer, u64 outer_offset,
                                 int free_bits, int n_octs, Fork * __restrict__ out_q, u32 * __restrict__ out_cnt,
                                 u32 max_out) {
    u64 gid = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total_outer) return;
    u64 idx = gid + outer_offset;
    int outer_free = free_bits - INNER_BITS;
    u64 base_id = idx >> outer_free;
    u64 hi_mask = idx & ((1ULL << outer_free) - 1ULL);

    Fork f = bases[base_id];
    u64 lo = f.lo, hi = f.hi;
    for (int k = 0; k < outer_free; k++) {
        if ((hi_mask >> k) & 1ULL) {
            lo ^= d_basis[k + INNER_BITS].lo;
            hi ^= d_basis[k + INNER_BITS].hi;
        }
    }

    constexpr u32 N_IN = 1u << INNER_BITS;
    for (u32 step = 0; step < N_IN; step++) {
        bool ok = true;
        #pragma unroll 1
        for (int oi = 0; oi < n_octs; oi++) {
            const OctCheck oc = d_octs[oi];
            u64 l = lo ^ oc.mlo, h = hi ^ oc.mhi;
            u64 r0 = rotl64(l + h, 17) + l;
            u64 f0 = (r0 >> 11) & MASK45;
            if (((f0 - oc.x_lo0) & MASK45) > oc.x_w0 && ((f0 - oc.x_lo1) & MASK45) > oc.x_w1) { ok = false; break; }
            u64 h1 = h ^ l;
            l = rotl64(l, 49) ^ h1 ^ (h1 << 21);
            h = rotl64(h1, 28);
            u64 r1 = rotl64(l + h, 17) + l;
            u64 f1 = (r1 >> 11) & MASK45;
            if (((f1 - oc.y_lo0) & MASK45) > oc.y_w0 && ((f1 - oc.y_lo1) & MASK45) > oc.y_w1) { ok = false; break; }
            h1 = h ^ l;
            l = rotl64(l, 49) ^ h1 ^ (h1 << 21);
            h = rotl64(h1, 28);
            u64 r2 = rotl64(l + h, 17) + l;
            u64 f2 = (r2 >> 11) & MASK45;
            if (((f2 - oc.z_lo0) & MASK45) > oc.z_w0 && ((f2 - oc.z_lo1) & MASK45) > oc.z_w1) { ok = false; break; }
        }
        if (ok) {
            u32 pos = atomicAdd(out_cnt, 1u);
            if (pos < max_out) out_q[pos] = {lo, hi};
        }
        if (step + 1 < N_IN) {
            int bit = __ffs(step + 1) - 1;
            lo ^= d_basis[bit].lo;
            hi ^= d_basis[bit].hi;
        }
    }
}

__device__ __forceinline__ float smooth5f(float t) { return t*t*t*(t*(t*6.0f - 15.0f) + 10.0f); }

__device__ __forceinline__ float grad_dot_dev(uint8_t idx, float x, float y, float z) {
    switch (idx & 15) {
        case 0: return  x + y; case 1: return -x + y; case 2: return  x - y; case 3: return -x - y;
        case 4: return  x + z; case 5: return -x + z; case 6: return  x - z; case 7: return -x - z;
        case 8: return  y + z; case 9: return -y + z; case 10: return y - z; case 11: return -y - z;
        case 12: return x + y; case 13: return -y + z; case 14: return -x + y; default: return -y - z;
    }
}

__global__ void k_check_perm_vtx(const Fork * __restrict__ cands, u32 n_cands,
                                 Fork * __restrict__ hits, u32 * __restrict__ n_hits, u32 max_hits) {
    __shared__ uint8_t smem[128 * 256];
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_cands) return;
    uint8_t *p = smem + threadIdx.x * 256;
    Fork f = cands[tid];
    u64 l = f.lo ^ d_perm_mlo, h = f.hi ^ d_perm_mhi;
    if ((l | h) == 0) { l = 0x9e3779b97f4a7c15ULL; h = 0x6a09e667f3bcc909ULL; }
    u64 r0 = xrsr_next_dev(l, h), r1 = xrsr_next_dev(l, h), r2 = xrsr_next_dev(l, h);
    uint8_t ix0 = (uint8_t)(r0 >> 56), iy0 = (uint8_t)(r1 >> 56), iz0 = (uint8_t)(r2 >> 56);
    float fy = (float)(((r1 >> 11) & MASK45) * 2.842170943040401e-14);
    float t2 = smooth5f(fy);
    for (int i = 0; i < 256; i++) p[i] = (uint8_t)i;
    for (int i = 0; i < 256; i++) {
        u32 j = xrsr_next_int_dev(l, h, 256u - i) + i;
        uint8_t tmp = p[i]; p[i] = p[j]; p[j] = tmp;
    }
    static const float GX[16] = {1,-1,1,-1, 1,-1,1,-1, 0,0,0,0, 1,0,-1,0};
    static const float GY[16] = {1,1,-1,-1, 0,0,0,0, 1,-1,1,-1, 1,-1,1,-1};
    static const float GZ[16] = {0,0,0,0, 1,1,-1,-1, 1,1,-1,-1, 0,1,0,-1};
    int nv = d_n_vtx; bool ok = true;
    for (int v = 0; v < nv; v++) {
        VtxCheck vc = d_vtx[v];
        uint8_t h1 = (uint8_t)(ix0 + vc.dx), h3 = (uint8_t)(iz0 + vc.dz);
        uint8_t a1 = (uint8_t)(p[h1] + iy0);
        uint8_t k0 = p[(uint8_t)(p[a1] + h3)] & 15;
        uint8_t k1 = p[(uint8_t)(p[(uint8_t)(a1 + 1)] + h3)] & 15;
        float a = (1.0f - t2)*GX[k0] + t2*GX[k1];
        float b = (1.0f - t2)*GZ[k0] + t2*GZ[k1];
        float c = (1.0f - t2)*GY[k0]*fy + t2*GY[k1]*(fy - 1.0f);
        float da = a - vc.a, db = b - vc.b, dc = c - vc.c;
        if (da*da + db*db + dc*dc > vc.tol2) { ok = false; break; }
    }
    if (ok) { u32 pos = atomicAdd(n_hits, 1u); if (pos < max_hits) hits[pos] = f; }
}

// Mode 2: ZERO-FIT direct Pearson correlation against raw/bandpassed field or biome sign samples!
__global__ void k_check_perm_corr(const Fork * __restrict__ cands, u32 n_cands,
                                  Fork * __restrict__ hits, u32 * __restrict__ n_hits, u32 max_hits) {
    __shared__ uint8_t smem[128 * 256];
    u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_cands) return;
    uint8_t *p = smem + threadIdx.x * 256;
    Fork f = cands[tid];
    u64 l = f.lo ^ d_perm_mlo, h = f.hi ^ d_perm_mhi;
    if ((l | h) == 0) { l = 0x9e3779b97f4a7c15ULL; h = 0x6a09e667f3bcc909ULL; }
    u64 r0 = xrsr_next_dev(l, h), r1 = xrsr_next_dev(l, h), r2 = xrsr_next_dev(l, h);
    double xo = (double)(r0 >> 11) * 2.842170943040401e-14; // [0, 256)
    double yo = (double)(r1 >> 11) * 2.842170943040401e-14;
    double zo = (double)(r2 >> 11) * 2.842170943040401e-14;
    uint8_t h2 = (uint8_t)(int)floor(yo);
    float d2 = (float)(yo - floor(yo)), t2 = smooth5f(d2);
    for (int i = 0; i < 256; i++) p[i] = (uint8_t)i;
    for (int i = 0; i < 256; i++) {
        u32 j = xrsr_next_int_dev(l, h, 256u - i) + i;
        uint8_t tmp = p[i]; p[i] = p[j]; p[j] = tmp;
    }
    int n = d_n_pts;
    double lac = d_perm_lac;
    float dot = 0.0f, sv2 = 0.0f;
    for (int i = 0; i < n; i++) {
        CorrPt pt = d_pts[i];
        double px = (double)pt.x * lac + xo, pz = (double)pt.z * lac + zo;
        double i1 = floor(px), i3 = floor(pz);
        float d1 = (float)(px - i1), d3 = (float)(pz - i3);
        uint8_t h1 = (uint8_t)(int)i1, h3 = (uint8_t)(int)i3;
        float t1 = smooth5f(d1), t3 = smooth5f(d3);
        uint8_t a1 = (uint8_t)(p[h1] + h2), b1 = (uint8_t)(p[(uint8_t)(h1 + 1)] + h2);
        uint8_t a2 = (uint8_t)(p[a1] + h3), b2 = (uint8_t)(p[b1] + h3);
        uint8_t a3 = (uint8_t)(p[(uint8_t)(a1 + 1)] + h3), b3 = (uint8_t)(p[(uint8_t)(b1 + 1)] + h3);
        float l1 = grad_dot_dev(p[a2], d1, d2, d3);
        float l2 = grad_dot_dev(p[b2], d1-1, d2, d3);
        float l3 = grad_dot_dev(p[a3], d1, d2-1, d3);
        float l4 = grad_dot_dev(p[b3], d1-1, d2-1, d3);
        float l5 = grad_dot_dev(p[(uint8_t)(a2+1)], d1, d2, d3-1);
        float l6 = grad_dot_dev(p[(uint8_t)(b2+1)], d1-1, d2, d3-1);
        float l7 = grad_dot_dev(p[(uint8_t)(a3+1)], d1, d2-1, d3-1);
        float l8 = grad_dot_dev(p[(uint8_t)(b3+1)], d1-1, d2-1, d3-1);
        l1 += t1*(l2 - l1); l3 += t1*(l4 - l3); l5 += t1*(l6 - l5); l7 += t1*(l8 - l7);
        l1 += t2*(l3 - l1); l5 += t2*(l7 - l5);
        float val = l1 + t3*(l5 - l1);
        dot += val * pt.target;
        sv2 += val * val;
    }
    if (dot > 0.0f && (dot * dot) > (d_corr_thresh * d_corr_thresh) * sv2) {
        u32 pos = atomicAdd(n_hits, 1u);
        if (pos < max_hits) hits[pos] = f;
    }
}

static u64 frac_to_u45(double x) {
    double f = fmod(x + 100.0, 1.0);
    return ((u64)floor(f * (double)(1ULL << 45))) & MASK45;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <subspace.bin> <vtx_check.txt | --corr corr_pts.txt>\n", argv[0]);
        return 1;
    }
    bool corr_mode = (argc >= 4 && strcmp(argv[2], "--corr") == 0);
    const char *check_path = corr_mode ? argv[3] : argv[2];

    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { perror("fopen subspace"); return 1; }
    int32_t hdr[4];
    if (fread(hdr, 4, 4, fi) != 4) return 1;
    int L = hdr[0], free_bits = hdr[1], n_bases = hdr[2], W = hdr[3];

    std::vector<OctCheck> octs(L);
    for (int l = 0; l < L; l++) {
        int32_t oi, fl; double vals[6];
        if (fread(&oi, 4, 1, fi) != 1 || fread(&fl, 4, 1, fi) != 1 || fread(vals, 8, 6, fi) != 6) return 1;
        Fork hm = HOST_HASH_OCT[oi + 12];
        OctCheck &oc = octs[l];
        oc.mlo = hm.lo; oc.mhi = hm.hi;
        auto set_iv = [](double c, double e, u64 &lo, u64 &w) {
            if (e >= 0.5) { lo = 0; w = MASK45; return; }
            lo = frac_to_u45(c - e); u64 hi = frac_to_u45(c + e);
            w = ((hi - lo) & MASK45) + 2ULL; if (w > MASK45) w = MASK45;
        };
        bool my = (fl & 1) != 0, ah = (fl & 2) != 0;
        set_iv(vals[0], vals[1], oc.x_lo0, oc.x_w0);
        if (ah) set_iv(vals[0] + 0.5, vals[1], oc.x_lo1, oc.x_w1); else { oc.x_lo1 = oc.x_lo0; oc.x_w1 = oc.x_w0; }
        set_iv(vals[2], vals[3], oc.y_lo0, oc.y_w0);
        if (my) set_iv(1.0 - vals[2], vals[3], oc.y_lo1, oc.y_w1); else { oc.y_lo1 = oc.y_lo0; oc.y_w1 = oc.y_w0; }
        set_iv(vals[4], vals[5], oc.z_lo0, oc.z_w0);
        if (ah) set_iv(vals[4] + 0.5, vals[5], oc.z_lo1, oc.z_w1); else { oc.z_lo1 = oc.z_lo0; oc.z_w1 = oc.z_w0; }
    }
    std::vector<Fork> basis(free_bits), bases(n_bases);
    for (int i = 0; i < free_bits; i++) if (fread(&basis[i], 16, 1, fi) != 1) return 1;
    for (int i = 0; i < n_bases; i++)   if (fread(&bases[i], 16, 1, fi) != 1) return 1;
    fclose(fi);

    int perm_oct_idx = -5;
    if (corr_mode) {
        FILE *fv = fopen(check_path, "r"); if (!fv) { perror("fopen corr"); return 1; }
        double lac = 0; float thresh = 0.35f;
        if (fscanf(fv, "%d %lf %f", &perm_oct_idx, &lac, &thresh) != 3) return 1;
        std::vector<CorrPt> pts;
        float x, z, t;
        while (fscanf(fv, "%f %f %f", &x, &z, &t) == 3 && pts.size() < 128) pts.push_back({x, z, t});
        fclose(fv);
        // Normalize target to zero mean, unit L2 norm!
        double m = 0, s2 = 0;
        for (auto &pt : pts) m += pt.target;
        m /= pts.size();
        for (auto &pt : pts) { pt.target -= (float)m; s2 += pt.target * pt.target; }
        float inv = 1.0f / (float)sqrt(s2 + 1e-30);
        for (auto &pt : pts) pt.target *= inv;
        int np = (int)pts.size();
        CUDA_CHECK(cudaMemcpyToSymbol(d_pts, pts.data(), np * sizeof(CorrPt)));
        CUDA_CHECK(cudaMemcpyToSymbol(d_n_pts, &np, 4));
        CUDA_CHECK(cudaMemcpyToSymbol(d_perm_lac, &lac, 8));
        CUDA_CHECK(cudaMemcpyToSymbol(d_corr_thresh, &thresh, 4));
        printf("Correlation mode: oct %d (lac=%.6f), %d pts, thresh=%.3f\n", perm_oct_idx, lac, np, thresh);
    } else {
        FILE *fv = fopen(check_path, "r"); if (!fv) { perror("fopen vtx"); return 1; }
        if (fscanf(fv, "%d", &perm_oct_idx) != 1) return 1;
        std::vector<VtxCheck> vtx;
        int dx, dz; float a, b, c, tol;
        while (fscanf(fv, "%d %d %f %f %f %f", &dx, &dz, &a, &b, &c, &tol) == 6 && vtx.size() < 32)
            vtx.push_back({dx, dz, a, b, c, tol*tol});
        fclose(fv);
        int nv = (int)vtx.size();
        CUDA_CHECK(cudaMemcpyToSymbol(d_vtx, vtx.data(), nv * sizeof(VtxCheck)));
        CUDA_CHECK(cudaMemcpyToSymbol(d_n_vtx, &nv, 4));
    }

    u64 total_cands = (u64)n_bases << free_bits;
    printf("Loaded subspace (W=%d): %d bases x 2^%d = %llu candidates (2^%.2f)\n",
           W, n_bases, free_bits, total_cands, log2((double)total_cands));

    CUDA_CHECK(cudaMemcpyToSymbol(d_octs, octs.data(), L * sizeof(OctCheck)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_basis, basis.data(), free_bits * sizeof(Fork)));
    Fork pm = HOST_HASH_OCT[perm_oct_idx + 12];
    CUDA_CHECK(cudaMemcpyToSymbol(d_perm_mlo, &pm.lo, 8));
    CUDA_CHECK(cudaMemcpyToSymbol(d_perm_mhi, &pm.hi, 8));

    Fork *d_bases, *d_q, *d_hits; u32 *d_qcnt, *d_hcnt;
    const u32 MAX_Q = 1u << 25, MAX_HITS = 1024;
    CUDA_CHECK(cudaMalloc(&d_bases, n_bases * sizeof(Fork)));
    CUDA_CHECK(cudaMemcpy(d_bases, bases.data(), n_bases * sizeof(Fork), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_q, MAX_Q * sizeof(Fork)));
    CUDA_CHECK(cudaMalloc(&d_hits, MAX_HITS * sizeof(Fork)));
    CUDA_CHECK(cudaMalloc(&d_qcnt, 4)); CUDA_CHECK(cudaMalloc(&d_hcnt, 4));
    CUDA_CHECK(cudaMemset(d_hcnt, 0, 4));

    constexpr int INNER_BITS = 8;
    int eff_inner = (free_bits >= INNER_BITS) ? INNER_BITS : 0;
    u64 total_outer = (u64)n_bases << (free_bits - eff_inner);
    u64 chunk_outer = 1ULL << 17; // 33.55M cands/chunk == MAX_Q -> zero overflow guaranteed!

    auto t0 = std::chrono::steady_clock::now();
    u64 total_pass1 = 0, overflows = 0;
    for (u64 off = 0; off < total_outer; off += chunk_outer) {
        u64 cnt = (off + chunk_outer <= total_outer) ? chunk_outer : (total_outer - off);
        CUDA_CHECK(cudaMemset(d_qcnt, 0, 4));
        u32 blocks = (u32)((cnt + 255) / 256);
        if (eff_inner == 8) k_filter_offsets<8><<<blocks, 256>>>(d_bases, cnt, off, free_bits, L, d_q, d_qcnt, MAX_Q);
        else                k_filter_offsets<0><<<blocks, 256>>>(d_bases, cnt, off, free_bits, L, d_q, d_qcnt, MAX_Q);
        u32 qn = 0; CUDA_CHECK(cudaMemcpy(&qn, d_qcnt, 4, cudaMemcpyDeviceToHost));
        total_pass1 += qn;
        if (qn > MAX_Q) overflows += (qn - MAX_Q);
        u32 tc = (qn < MAX_Q) ? qn : MAX_Q;
        if (tc > 0) {
            u32 pb = (tc + 127) / 128;
            if (corr_mode) k_check_perm_corr<<<pb, 128>>>(d_q, tc, d_hits, d_hcnt, MAX_HITS);
            else           k_check_perm_vtx<<<pb, 128>>>(d_q, tc, d_hits, d_hcnt, MAX_HITS);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    u32 nh = 0; CUDA_CHECK(cudaMemcpy(&nh, d_hcnt, 4, cudaMemcpyDeviceToHost));
    std::vector<Fork> hits(nh < MAX_HITS ? nh : MAX_HITS);
    if (!hits.empty()) CUDA_CHECK(cudaMemcpy(hits.data(), d_hits, hits.size()*sizeof(Fork), cudaMemcpyDeviceToHost));
    printf("DONE in %.4f s! Throughput = %.2f B cands/s | Pass-1 = %llu (%.4f%%, ovf=%llu) | Hits = %u\n",
           dt, (double)total_cands / dt / 1e9, total_pass1, 100.0*(double)total_pass1/(double)total_cands, overflows, nh);
    for (const auto &h : hits) printf("HIT %016llx %016llx\n", h.lo, h.hi);
    return 0;
}
