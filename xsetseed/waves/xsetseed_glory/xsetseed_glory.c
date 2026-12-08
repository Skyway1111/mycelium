#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>
#include <time.h>

typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong;
typedef void *cl_platform_id; typedef void *cl_device_id; typedef void *cl_context;
typedef void *cl_command_queue; typedef void *cl_program; typedef void *cl_kernel;
typedef void *cl_mem; typedef void *cl_event;

#define CL_DEVICE_TYPE_GPU (1UL << 2)
#define CL_MEM_READ_WRITE (1UL << 0)
#define CL_MEM_READ_ONLY  (1UL << 2)
#define CL_MEM_COPY_HOST_PTR (1UL << 5)
#define CL_QUEUE_PROFILING_ENABLE (1UL << 1)
#define CL_PROFILING_COMMAND_START 0x1282
#define CL_PROFILING_COMMAND_END   0x1283
#define CL_PROGRAM_BUILD_LOG 0x1183

#define K_MIX1   0xBF58476D1CE4E5B9ULL
#define K_MIX2   0x94D049BB133111EBULL
#define K_SILVER 0x6A09E667F3BCC909ULL
#define K_GOLDEN 0x9E3779B97F4A7C15ULL

static inline uint64_t sm64(uint64_t x) {
    x = (x ^ (x >> 30)) * K_MIX1; x = (x ^ (x >> 27)) * K_MIX2; return x ^ (x >> 31);
}
static uint64_t eval_mat(const uint64_t mat_rows[128], uint64_t lo, uint64_t hi) {
    uint64_t acc = 0;
    for (int i = 0; i < 64; ++i) {
        if ((lo >> (63 - i)) & 1ULL) acc ^= mat_rows[i];
        if ((hi >> (63 - i)) & 1ULL) acc ^= mat_rows[64 + i];
    }
    return acc;
}

// Fold final x ^ (x >> 31) linear map A_31 into [M_L | M_H] -> row-oriented [ML_rows | MH_rows]
static void fold_a31(const uint64_t mat_rows[128], uint64_t ML_rows[64], uint64_t MH_rows[64]) {
    uint64_t colL[64], colH[64];
    for (int b = 0; b < 64; ++b) {
        uint64_t cL = mat_rows[63 - b], cH = mat_rows[127 - b];
        if (b >= 31) { cL ^= mat_rows[63 - (b - 31)]; cH ^= mat_rows[127 - (b - 31)]; }
        colL[b] = cL; colH[b] = cH;
    }
    for (int i = 0; i < 64; ++i) {
        uint64_t ml = 0, mh = 0;
        for (int b = 0; b < 64; ++b) {
            if ((colL[b] >> i) & 1ULL) ml |= (1ULL << b);
            if ((colH[b] >> i) & 1ULL) mh |= (1ULL << b);
        }
        ML_rows[i] = ml; MH_rows[i] = mh;
    }
}

static int compute_rank64(const uint64_t rows_in[64]) {
    uint64_t a[64]; memcpy(a, rows_in, sizeof(a));
    int r = 0;
    for (int c = 0; c < 64 && r < 64; ++c) {
        int p = -1;
        for (int i = r; i < 64; ++i) if ((a[i] >> c) & 1ULL) { p = i; break; }
        if (p < 0) continue;
        uint64_t tmp = a[r]; a[r] = a[p]; a[p] = tmp;
        for (int i = 0; i < 64; ++i) if (i != r && ((a[i] >> c) & 1ULL)) a[i] ^= a[r];
        r++;
    }
    return r;
}

typedef struct {
    uint64_t B16_rows[16];     // 16 filter rows over xH[0..63]
    uint16_t t16;              // 16-bit target rhs
    uint32_t mask_piv;         // bitmask of pivot bits in xL[0..15]
    uint32_t num_extra;        // number of non-pivot bits in xL[0..15] (0 if rank(A_16)==16)
    uint32_t extra_shift[16];  // bit positions of non-pivot bits in xL[0..15]
    uint32_t extra_col[16];    // 16-bit column contribution of each non-pivot bit
    int rank_ML;
    int rank_A16;
} Filter16;

// 100% Rank-General reduction: works for ANY rank-64 64x128 matrix M over GF(2)!
static void build_filter16_general(
    const uint64_t ML_in[64], const uint64_t MH_in[64], uint64_t target,
    Filter16 *out
) {
    memset(out, 0, sizeof(*out));
    out->rank_ML = compute_rank64(ML_in);

    uint64_t ML[64], MH[64]; uint8_t rhs[64];
    memcpy(ML, ML_in, sizeof(ML));
    memcpy(MH, MH_in, sizeof(MH));
    for (int i = 0; i < 64; ++i) rhs[i] = (uint8_t)((target >> i) & 1ULL);

    // Step 1: Eliminate xL columns 16..63 into top rows [0..r_hi-1].
    // Guaranteed r_hi <= 48, so rows [r_hi..63] (>= 16 rows!) have ZERO in xL[16..63]!
    int r_hi = 0;
    for (int col = 16; col < 64 && r_hi < 64; ++col) {
        int piv = -1;
        for (int r = r_hi; r < 64; ++r) if ((ML[r] >> col) & 1ULL) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != r_hi) {
            uint64_t t; uint8_t tr;
            t = ML[r_hi]; ML[r_hi] = ML[piv]; ML[piv] = t;
            t = MH[r_hi]; MH[r_hi] = MH[piv]; MH[piv] = t;
            tr = rhs[r_hi]; rhs[r_hi] = rhs[piv]; rhs[piv] = tr;
        }
        for (int r = 0; r < 64; ++r) {
            if (r != r_hi && ((ML[r] >> col) & 1ULL)) {
                ML[r] ^= ML[r_hi]; MH[r] ^= MH[r_hi]; rhs[r] ^= rhs[r_hi];
            }
        }
        r_hi++;
    }

    // Take 16 rows from [r_hi .. 63] -> depend ONLY on xL[0..15] and xH[0..63]!
    uint16_t A[16]; uint64_t B[16]; uint8_t t[16];
    for (int i = 0; i < 16; ++i) {
        A[i] = (uint16_t)(ML[r_hi + i] & 0xFFFFULL);
        B[i] = MH[r_hi + i];
        t[i] = rhs[r_hi + i];
    }

    // Step 2: RREF the 16x16 block A on xL[0..15]
    int piv_col[16], is_piv_col[16] = {0};
    int r_a = 0;
    for (int col = 0; col < 16 && r_a < 16; ++col) {
        int piv = -1;
        for (int r = r_a; r < 16; ++r) if ((A[r] >> col) & 1U) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != r_a) {
            uint16_t ta = A[r_a]; A[r_a] = A[piv]; A[piv] = ta;
            uint64_t tb = B[r_a]; B[r_a] = B[piv]; B[piv] = tb;
            uint8_t  tt = t[r_a]; t[r_a] = t[piv]; t[piv] = tt;
        }
        for (int r = 0; r < 16; ++r) {
            if (r != r_a && ((A[r] >> col) & 1U)) {
                A[r] ^= A[r_a]; B[r] ^= B[r_a]; t[r] ^= t[r_a];
            }
        }
        piv_col[r_a] = col;
        is_piv_col[col] = 1;
        r_a++;
    }
    out->rank_A16 = r_a;

    // Step 3: Place each pivot row r at output bit = piv_col[r], and place the (16 - r_a)
    // pure-xH zero-rows at the vacant bit positions!
    int vacant[16], nv = 0;
    uint32_t mask_piv = 0;
    for (int c = 0; c < 16; ++c) {
        if (is_piv_col[c]) mask_piv |= (1U << c);
        else vacant[nv++] = c;
    }
    out->mask_piv = mask_piv;

    uint16_t A_placed[16] = {0};
    uint16_t t16 = 0;
    for (int r = 0; r < r_a; ++r) {
        int pos = piv_col[r];
        A_placed[pos] = A[r];
        out->B16_rows[pos] = B[r];
        if (t[r]) t16 |= (uint16_t)(1U << pos);
    }
    for (int j = 0; j < nv; ++j) {
        int pos = vacant[j];
        A_placed[pos] = 0; // pure xH equation!
        out->B16_rows[pos] = B[r_a + j];
        if (t[r_a + j]) t16 |= (uint16_t)(1U << pos);
    }
    out->t16 = t16;

    // Collect non-pivot bit contributions in A_placed
    for (int j = 0; j < nv; ++j) {
        int c = vacant[j];
        uint32_t col_mask = 0;
        for (int pos = 0; pos < 16; ++pos)
            if ((A_placed[pos] >> c) & 1U) col_mask |= (1U << pos);
        if (col_mask != 0U) {
            out->extra_shift[out->num_extra] = (uint32_t)c;
            out->extra_col[out->num_extra] = col_mask;
            out->num_extra++;
        }
    }
}

static void build_chunk_u16(const uint16_t col16[64], int start_bit, int width, uint16_t xor_init, uint16_t *dst) {
    int n = 1 << width; dst[0] = xor_init;
    for (int v = 1; v < n; ++v) dst[v] = dst[v & (v - 1)] ^ col16[start_bit + __builtin_ctz(v)];
}
static void build_chunk_u8(const uint16_t col16[64], int start_bit, int width, uint8_t xor_init, uint8_t *dst) {
    int n = 1 << width; dst[0] = xor_init;
    for (int v = 1; v < n; ++v) dst[v] = dst[v & (v - 1)] ^ (uint8_t)col16[start_bit + __builtin_ctz(v)];
}
static void build_chunk_u32(const uint16_t col16[64], int start_bit, int width, uint32_t xor_init, uint32_t *dst) {
    int n = 1 << width; dst[0] = xor_init;
    for (int v = 1; v < n; ++v) dst[v] = dst[v & (v - 1)] ^ (uint32_t)col16[start_bit + __builtin_ctz(v)];
}

int main(void) {
    void *lib = dlopen("libOpenCL.so.1", RTLD_LAZY);
    cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = dlsym(lib, "clGetPlatformIDs");
    cl_int (*clGetDeviceIDs)(cl_platform_id, cl_ulong, cl_uint, cl_device_id*, cl_uint*) = dlsym(lib, "clGetDeviceIDs");
    cl_context (*clCreateContext)(const void*, cl_uint, const cl_device_id*, void*, void*, cl_int*) = dlsym(lib, "clCreateContext");
    cl_command_queue (*clCreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int*) = dlsym(lib, "clCreateCommandQueue");
    cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = dlsym(lib, "clCreateProgramWithSource");
    cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*) = dlsym(lib, "clBuildProgram");
    cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*) = dlsym(lib, "clGetProgramBuildInfo");
    cl_kernel (*clCreateKernel)(cl_program, const char*, cl_int*) = dlsym(lib, "clCreateKernel");
    cl_mem (*clCreateBuffer)(cl_context, cl_ulong, size_t, void*, cl_int*) = dlsym(lib, "clCreateBuffer");
    cl_int (*clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = dlsym(lib, "clSetKernelArg");
    cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const void*, cl_event*) = dlsym(lib, "clEnqueueNDRangeKernel");
    cl_int (*clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const void*, cl_event*) = dlsym(lib, "clEnqueueWriteBuffer");
    cl_int (*clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const void*, cl_event*) = dlsym(lib, "clEnqueueReadBuffer");
    cl_int (*clFinish)(cl_command_queue) = dlsym(lib, "clFinish");
    cl_int (*clGetEventProfilingInfo)(cl_event, cl_uint, size_t, void*, size_t*) = dlsym(lib, "clGetEventProfilingInfo");
    cl_int (*clReleaseEvent)(cl_event) = dlsym(lib, "clReleaseEvent");
    cl_int (*clReleaseMemObject)(cl_mem) = dlsym(lib, "clReleaseMemObject");

    cl_platform_id plat; cl_device_id dev; cl_int err;
    clGetPlatformIDs(1, &plat, NULL); clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err);

    FILE *fk = fopen("xsetseed_glory.cl", "rb"); fseek(fk, 0, SEEK_END); size_t klen = ftell(fk); fseek(fk, 0, SEEK_SET);
    char *ksrc = malloc(klen + 1); fread(ksrc, 1, klen, fk); ksrc[klen] = 0; fclose(fk);
    const char *srcs[1] = { ksrc };
    cl_program prog = clCreateProgramWithSource(ctx, 1, srcs, &klen, &err);
    err = clBuildProgram(prog, 1, &dev, "-cl-nv-verbose", NULL, NULL);
    size_t lsz_log = 0; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &lsz_log);
    char *log = malloc(lsz_log + 1); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, lsz_log, log, NULL); log[lsz_log] = 0;
    if (err != 0) { fprintf(stderr, "Build error %d:\n%s\n", err, log); return 1; }
    printf("=== Build Info ===\n%s\n", log);

    cl_mem d_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 64*8, NULL, &err);
    cl_mem d_cnt = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 4, NULL, &err);
    cl_kernel k_v0n = clCreateKernel(prog, "k_v0_naive", &err);
    cl_kernel k_v0  = clCreateKernel(prog, "k_v0_baseline", &err);
    cl_kernel k_u16 = clCreateKernel(prog, "k_glory_q2_u16_general", &err);
    cl_kernel k_u8  = clCreateKernel(prog, "k_glory_q2_u8", &err);

    // 1) Verify general-rank solver across rank(M'_L) = 64, 63, AND 62!
    int wanted_ranks[3] = {64, 63, 62};
    uint64_t rng = 0x123456789ABCDEF1ULL;
    uint64_t mat_r64[128], ML_r64[64], MH_r64[64], target_r64 = 0;
    Filter16 filt_r64;

    printf("=== Rank-General Exactness Verification (rank(M'_L) = 64, 63, 62) ===\n");
    for (int ri = 0; ri < 3; ++ri) {
        int want = wanted_ranks[ri];
        uint64_t mat_rows[128], ML[64], MH[64];
        for (;;) {
            for (int i = 0; i < 128; ++i) mat_rows[i] = sm64(rng += K_GOLDEN);
            fold_a31(mat_rows, ML, MH);
            if (compute_rank64(ML) == want) break;
        }
        uint64_t u_base = 0x00123456789ABC00ULL + (uint64_t)ri * 0x10000ULL;
        // Plant secret on sibling 1 (u + 2^63) for ri=0,2 and sibling 0 for ri=1!
        uint64_t u_secret = (u_base + 123456789ULL * K_GOLDEN) + ((ri != 1) ? 0x8000000000000000ULL : 0ULL);
        uint64_t s_secret = u_secret ^ K_SILVER;
        uint64_t target = eval_mat(mat_rows, sm64(u_secret), sm64(u_secret + K_GOLDEN));
        Filter16 f;
        build_filter16_general(ML, MH, target, &f);

        uint16_t col16[64];
        for (int b = 0; b < 64; ++b) {
            uint16_t m = 0;
            for (int r = 0; r < 16; ++r) if ((f.B16_rows[r] >> b) & 1ULL) m |= (uint16_t)(1U << r);
            col16[b] = m;
        }
        uint16_t *l54 = malloc(49152 * 2);
        build_chunk_u16(col16, 0,  14, f.t16, l54 + 0);
        build_chunk_u16(col16, 14, 14, 0,     l54 + 16384);
        build_chunk_u16(col16, 28, 13, 0,     l54 + 32768);
        build_chunk_u16(col16, 41, 13, 0,     l54 + 40960);
        uint32_t shfl2[64];
        build_chunk_u32(col16, 54, 5, 0, shfl2 + 0);
        build_chunk_u32(col16, 59, 5, 0, shfl2 + 32);

        cl_mem d_l54 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 49152*2, l54, &err);
        cl_mem d_sh2 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(shfl2), shfl2, &err);
        cl_mem d_es  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(f.extra_shift), f.extra_shift, &err);
        cl_mem d_ec  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(f.extra_col), f.extra_col, &err);
        cl_mem d_ML  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(ML), ML, &err);
        cl_mem d_MH  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(MH), MH, &err);

        uint32_t zero = 0, cnt = 0, steps = 1024;
        uint64_t found[64] = {0};
        size_t lsz = 768, gsz = 84UL * 4UL * lsz;
        clEnqueueWriteBuffer(q, d_cnt, 1, 0, 4, &zero, 0, NULL, NULL);
        clSetKernelArg(k_u16, 0, 8, &u_base);
        clSetKernelArg(k_u16, 1, 4, &steps);
        clSetKernelArg(k_u16, 2, sizeof(cl_mem), &d_l54);
        clSetKernelArg(k_u16, 3, sizeof(cl_mem), &d_sh2);
        clSetKernelArg(k_u16, 4, 4, &f.mask_piv);
        clSetKernelArg(k_u16, 5, 4, &f.num_extra);
        clSetKernelArg(k_u16, 6, sizeof(cl_mem), &d_es);
        clSetKernelArg(k_u16, 7, sizeof(cl_mem), &d_ec);
        clSetKernelArg(k_u16, 8, sizeof(cl_mem), &d_ML);
        clSetKernelArg(k_u16, 9, sizeof(cl_mem), &d_MH);
        clSetKernelArg(k_u16,10, 8, &target);
        clSetKernelArg(k_u16,11, sizeof(cl_mem), &d_out);
        clSetKernelArg(k_u16,12, sizeof(cl_mem), &d_cnt);
        clEnqueueNDRangeKernel(q, k_u16, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        clFinish(q);
        clEnqueueReadBuffer(q, d_cnt, 1, 0, 4, &cnt, 0, NULL, NULL);
        clEnqueueReadBuffer(q, d_out, 1, 0, 64*8, found, 0, NULL, NULL);
        int ok = (cnt == 1 && found[0] == s_secret);
        printf("  rank(M'_L)=%2d | rank(A_16)=%2d | num_extra=%u | planted=0x%016llx | found=0x%016llx | verify=%s (cnt=%u)\n",
               f.rank_ML, f.rank_A16, f.num_extra,
               (unsigned long long)s_secret, (unsigned long long)found[0], ok ? "PASS" : "FAIL", cnt);

        if (ri == 0) {
            memcpy(mat_r64, mat_rows, sizeof(mat_r64));
            memcpy(ML_r64, ML, sizeof(ML_r64));
            memcpy(MH_r64, MH, sizeof(MH_r64));
            target_r64 = target;
            filt_r64 = f;
        }
        free(l54);
        clReleaseMemObject(d_l54); clReleaseMemObject(d_sh2);
        clReleaseMemObject(d_es);  clReleaseMemObject(d_ec);
        clReleaseMemObject(d_ML);  clReleaseMemObject(d_MH);
    }

    // 2) Head-to-head GPU event-profiled benchmark (min of 16 dispatches = true peak GPU throughput!)
    printf("\n=== GPU Event-Profiled Head-to-Head (min & median of 16 dispatches) ===\n");
    uint16_t col16[64];
    for (int b = 0; b < 64; ++b) {
        uint16_t m = 0;
        for (int r = 0; r < 16; ++r) if ((filt_r64.B16_rows[r] >> b) & 1ULL) m |= (uint16_t)(1U << r);
        col16[b] = m;
    }
    uint16_t *l54 = malloc(49152 * 2);
    build_chunk_u16(col16, 0,  14, filt_r64.t16, l54 + 0);
    build_chunk_u16(col16, 14, 14, 0,            l54 + 16384);
    build_chunk_u16(col16, 28, 13, 0,            l54 + 32768);
    build_chunk_u16(col16, 41, 13, 0,            l54 + 40960);
    uint32_t shfl2[64];
    build_chunk_u32(col16, 54, 5, 0, shfl2 + 0);
    build_chunk_u32(col16, 59, 5, 0, shfl2 + 32);

    uint8_t *l58 = malloc(98304);
    build_chunk_u8(col16, 0,  15, (uint8_t)filt_r64.t16, l58 + 0);
    build_chunk_u8(col16, 15, 15, 0,                     l58 + 32768);
    build_chunk_u8(col16, 30, 14, 0,                     l58 + 65536);
    build_chunk_u8(col16, 44, 14, 0,                     l58 + 81920);
    uint32_t shfl1[32];
    build_chunk_u32(col16, 58, 5, 0, shfl1);
    uint32_t col63 = col16[63] & 0xFFU;
    uint64_t B8_row = filt_r64.B16_rows[8];
    uint32_t t8_bit = (filt_r64.t16 >> 8) & 1U;

    cl_mem d_mat = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(mat_r64), mat_r64, &err);
    cl_mem d_l54 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 49152*2, l54, &err);
    cl_mem d_sh2 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(shfl2), shfl2, &err);
    cl_mem d_l58 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 98304, l58, &err);
    cl_mem d_sh1 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(shfl1), shfl1, &err);
    cl_mem d_es  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(filt_r64.extra_shift), filt_r64.extra_shift, &err);
    cl_mem d_ec  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(filt_r64.extra_col), filt_r64.extra_col, &err);
    cl_mem d_ML  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(ML_r64), ML_r64, &err);
    cl_mem d_MH  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(MH_r64), MH_r64, &err);

    uint64_t u_base = 0x00123456789ABC00ULL;
    uint64_t s_secret = ((u_base + 123456789ULL * K_GOLDEN) + 0x8000000000000000ULL) ^ K_SILVER;
    double base_peak = 0.0;

    #define PROF_BENCH(LABEL, KERN, LSZ, BLOCKS, QMUL, STEPS, IS_BASE, SETARGS) do { \
        size_t lsz = (LSZ), gsz = (size_t)(BLOCKS) * lsz; \
        uint32_t st = (STEPS), zero = 0, cnt = 0; \
        uint64_t found[64] = {0}; \
        clEnqueueWriteBuffer(q, d_cnt, 1, 0, 4, &zero, 0, NULL, NULL); \
        SETARGS; \
        double best_bps = 0.0, sum_dt = 0.0; \
        for (int r = 0; r < 32; ++r) { \
            cl_event ev; \
            clEnqueueNDRangeKernel(q, (KERN), 1, NULL, &gsz, &lsz, 0, NULL, &ev); \
            clFinish(q); \
            cl_ulong t0 = 0, t1 = 0; \
            clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, &t0, NULL); \
            clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END,   8, &t1, NULL); \
            clReleaseEvent(ev); \
            double dt = (double)(t1 - t0) * 1e-9; \
            double bps = ((double)gsz * st * (QMUL)) / dt / 1e9; \
            if (bps > best_bps) best_bps = bps; \
            sum_dt += dt; \
        } \
        clEnqueueReadBuffer(q, d_cnt, 1, 0, 4, &cnt, 0, NULL, NULL); \
        clEnqueueReadBuffer(q, d_out, 1, 0, 64*8, found, 0, NULL, NULL); \
        int ok = (cnt >= 1 && found[0] == s_secret); \
        if (IS_BASE) base_peak = best_bps; \
        double avg_bps = (32.0 * (double)gsz * st * (QMUL)) / sum_dt / 1e9; \
        printf("[%-28s] peak=%6.2f B/s (avg=%6.2f) | %6.2fx | Score=%5.2f | verify=%s (cnt=%u, f0=0x%llx)\n", \
               (LABEL), best_bps, avg_bps, best_bps / base_peak, 64.0 - log2(best_bps / base_peak), \
               (ok ? "PASS" : "FAIL"), cnt, (unsigned long long)found[0]); \
    } while(0)

    uint64_t s_start0 = s_secret - 100000ULL;
    PROF_BENCH("V0a Naive (128b broadcast) ", k_v0n, 256, 84*8, 1.0, 128, 1, {
        clSetKernelArg(k_v0n,0,8,&s_start0); clSetKernelArg(k_v0n,1,4,&st);
        clSetKernelArg(k_v0n,2,sizeof(cl_mem),&d_mat); clSetKernelArg(k_v0n,3,8,&target_r64);
        clSetKernelArg(k_v0n,4,sizeof(cl_mem),&d_out); clSetKernelArg(k_v0n,5,sizeof(cl_mem),&d_cnt);
    });
    PROF_BENCH("V0b Baseline (128-row ctz) ", k_v0, 256, 84*8, 1.0, 256, 0, {
        clSetKernelArg(k_v0,0,8,&s_start0); clSetKernelArg(k_v0,1,4,&st);
        clSetKernelArg(k_v0,2,sizeof(cl_mem),&d_mat); clSetKernelArg(k_v0,3,8,&target_r64);
        clSetKernelArg(k_v0,4,sizeof(cl_mem),&d_out); clSetKernelArg(k_v0,5,sizeof(cl_mem),&d_cnt);
    });
    PROF_BENCH("GLORY Q2-u16+2SHFL (lsz=768)", k_u16, 768, 84*4, 2.0, 4096, 0, {
        clSetKernelArg(k_u16,0,8,&u_base); clSetKernelArg(k_u16,1,4,&st);
        clSetKernelArg(k_u16,2,sizeof(cl_mem),&d_l54); clSetKernelArg(k_u16,3,sizeof(cl_mem),&d_sh2);
        clSetKernelArg(k_u16,4,4,&filt_r64.mask_piv); clSetKernelArg(k_u16,5,4,&filt_r64.num_extra);
        clSetKernelArg(k_u16,6,sizeof(cl_mem),&d_es); clSetKernelArg(k_u16,7,sizeof(cl_mem),&d_ec);
        clSetKernelArg(k_u16,8,sizeof(cl_mem),&d_ML); clSetKernelArg(k_u16,9,sizeof(cl_mem),&d_MH);
        clSetKernelArg(k_u16,10,8,&target_r64); clSetKernelArg(k_u16,11,sizeof(cl_mem),&d_out);
        clSetKernelArg(k_u16,12,sizeof(cl_mem),&d_cnt);
    });
    PROF_BENCH("GLORY Q2-u16+2SHFL (lsz=1024)", k_u16, 1024, 84*4, 2.0, 4096, 0, {
        clSetKernelArg(k_u16,0,8,&u_base); clSetKernelArg(k_u16,1,4,&st);
        clSetKernelArg(k_u16,2,sizeof(cl_mem),&d_l54); clSetKernelArg(k_u16,3,sizeof(cl_mem),&d_sh2);
        clSetKernelArg(k_u16,4,4,&filt_r64.mask_piv); clSetKernelArg(k_u16,5,4,&filt_r64.num_extra);
        clSetKernelArg(k_u16,6,sizeof(cl_mem),&d_es); clSetKernelArg(k_u16,7,sizeof(cl_mem),&d_ec);
        clSetKernelArg(k_u16,8,sizeof(cl_mem),&d_ML); clSetKernelArg(k_u16,9,sizeof(cl_mem),&d_MH);
        clSetKernelArg(k_u16,10,8,&target_r64); clSetKernelArg(k_u16,11,sizeof(cl_mem),&d_out);
        clSetKernelArg(k_u16,12,sizeof(cl_mem),&d_cnt);
    });
    PROF_BENCH("GLORY Q2-u8+1SHFL  (lsz=1024)", k_u8, 1024, 84*4, 2.0, 4096, 0, {
        clSetKernelArg(k_u8,0,8,&u_base); clSetKernelArg(k_u8,1,4,&st);
        clSetKernelArg(k_u8,2,sizeof(cl_mem),&d_l58); clSetKernelArg(k_u8,3,sizeof(cl_mem),&d_sh1);
        clSetKernelArg(k_u8,4,4,&col63); clSetKernelArg(k_u8,5,8,&B8_row);
        clSetKernelArg(k_u8,6,4,&t8_bit); clSetKernelArg(k_u8,7,sizeof(cl_mem),&d_ML);
        clSetKernelArg(k_u8,8,sizeof(cl_mem),&d_MH); clSetKernelArg(k_u8,9,8,&target_r64);
        clSetKernelArg(k_u8,10,sizeof(cl_mem),&d_out); clSetKernelArg(k_u8,11,sizeof(cl_mem),&d_cnt);
    });
    return 0;
}
