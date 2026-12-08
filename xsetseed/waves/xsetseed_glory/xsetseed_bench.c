#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>
#include <time.h>

typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef void *cl_platform_id;
typedef void *cl_device_id;
typedef void *cl_context;
typedef void *cl_command_queue;
typedef void *cl_program;
typedef void *cl_kernel;
typedef void *cl_mem;
typedef cl_ulong cl_device_type;
typedef cl_ulong cl_mem_flags;
typedef cl_ulong cl_command_queue_properties;

#define CL_DEVICE_TYPE_GPU (1UL << 2)
#define CL_MEM_READ_WRITE (1UL << 0)
#define CL_MEM_READ_ONLY  (1UL << 2)
#define CL_MEM_COPY_HOST_PTR (1UL << 5)
#define CL_PROGRAM_BUILD_LOG 0x1183

#define K_MIX1   0xBF58476D1CE4E5B9ULL
#define K_MIX2   0x94D049BB133111EBULL
#define K_SILVER 0x6A09E667F3BCC909ULL
#define K_GOLDEN 0x9E3779B97F4A7C15ULL

static inline uint64_t sm64(uint64_t x) {
    x = (x ^ (x >> 30)) * K_MIX1;
    x = (x ^ (x >> 27)) * K_MIX2;
    return x ^ (x >> 31);
}

static inline uint64_t sm64_no31(uint64_t x) {
    x = (x ^ (x >> 30)) * K_MIX1;
    return (x ^ (x >> 27)) * K_MIX2;
}

static uint64_t eval_mat(const uint64_t mat_rows[128], uint64_t lo, uint64_t hi) {
    uint64_t acc = 0;
    for (int i = 0; i < 64; ++i) {
        if ((lo >> (63 - i)) & 1ULL) acc ^= mat_rows[i];
        if ((hi >> (63 - i)) & 1ULL) acc ^= mat_rows[64 + i];
    }
    return acc;
}

// Convert README row-format (mat_rows[0..127], where row r is the column vector for input bit r:
// r=0..63 = MSB..LSB of lo, r=64..127 = MSB..LSB of hi) into RREF: xL ^ (B * xH) == t_rref
// AFTER folding A_31 (out = x ^ (x >> 31))!
// Returns 1 if M'_L is invertible (rank 64), else 0.
static int build_rref(const uint64_t mat_rows[128], uint64_t target, uint64_t B_rows[64], uint64_t *t_rref) {
    // First fold A_31: bit b of x (LSB=0..MSB=63) contributes to out bit b, and if b >= 31 also out bit b-31!
    uint64_t colL[64], colH[64];
    for (int b = 0; b < 64; ++b) {
        uint64_t cL = mat_rows[63 - b];
        uint64_t cH = mat_rows[127 - b];
        if (b >= 31) {
            cL ^= mat_rows[63 - (b - 31)];
            cH ^= mat_rows[127 - (b - 31)];
        }
        colL[b] = cL;
        colH[b] = cH;
    }

    // Build 64 equations: row i has left mask ML[i] (bit b = colL[b] bit i), right mask MH[i], rhs bit (target >> i)&1
    uint64_t ML[64], MH[64];
    uint8_t rhs[64];
    for (int i = 0; i < 64; ++i) {
        uint64_t ml = 0, mh = 0;
        for (int b = 0; b < 64; ++b) {
            if ((colL[b] >> i) & 1ULL) ml |= (1ULL << b);
            if ((colH[b] >> i) & 1ULL) mh |= (1ULL << b);
        }
        ML[i] = ml;
        MH[i] = mh;
        rhs[i] = (uint8_t)((target >> i) & 1ULL);
    }

    // Gauss-Jordan elimination over GF(2) on ML -> I_64
    for (int col = 0; col < 64; ++col) {
        int piv = -1;
        for (int r = col; r < 64; ++r) {
            if ((ML[r] >> col) & 1ULL) { piv = r; break; }
        }
        if (piv < 0) return 0; // rank < 64
        if (piv != col) {
            uint64_t t; uint8_t tr;
            t = ML[col]; ML[col] = ML[piv]; ML[piv] = t;
            t = MH[col]; MH[col] = MH[piv]; MH[piv] = t;
            tr = rhs[col]; rhs[col] = rhs[piv]; rhs[piv] = tr;
        }
        for (int r = 0; r < 64; ++r) {
            if (r != col && ((ML[r] >> col) & 1ULL)) {
                ML[r] ^= ML[col];
                MH[r] ^= MH[col];
                rhs[r] ^= rhs[col];
            }
        }
    }

    uint64_t tr = 0;
    for (int i = 0; i < 64; ++i) {
        B_rows[i] = MH[i];
        if (rhs[i]) tr |= (1ULL << i);
    }
    *t_rref = tr;
    return 1;
}

static void build_lut16_6chunk(const uint64_t B_rows[64], uint16_t lut[10240]) {
    // Column i (0..63) of B_rows[0..15] as a 16-bit mask
    uint16_t col16[64];
    for (int b = 0; b < 64; ++b) {
        uint16_t m = 0;
        for (int r = 0; r < 16; ++r) {
            if ((B_rows[r] >> b) & 1ULL) m |= (uint16_t)(1U << r);
        }
        col16[b] = m;
    }
    // 6 chunks: [0..10], [11..21], [22..31], [32..42], [43..53], [54..63]
    int starts[6] = { 0, 11, 22, 32, 43, 54 };
    int widths[6] = { 11, 11, 10, 11, 11, 10 };
    int offs[6]   = { 0, 2048, 4096, 5120, 7168, 9216 };
    for (int c = 0; c < 6; ++c) {
        int n = 1 << widths[c];
        lut[offs[c]] = 0;
        for (int v = 1; v < n; ++v) {
            int lsb = __builtin_ctz(v);
            lut[offs[c] + v] = lut[offs[c] + (v & (v - 1))] ^ col16[starts[c] + lsb];
        }
    }
}

static void build_lut16_8byte(const uint64_t B_rows[64], uint16_t lut[2048]) {
    uint16_t col16[64];
    for (int b = 0; b < 64; ++b) {
        uint16_t m = 0;
        for (int r = 0; r < 16; ++r) {
            if ((B_rows[r] >> b) & 1ULL) m |= (uint16_t)(1U << r);
        }
        col16[b] = m;
    }
    for (int c = 0; c < 8; ++c) {
        lut[c * 256] = 0;
        for (int v = 1; v < 256; ++v) {
            int lsb = __builtin_ctz(v);
            lut[c * 256 + v] = lut[c * 256 + (v & (v - 1))] ^ col16[c * 8 + lsb];
        }
    }
}

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *cl_path = argv[1];
    // Generate a random invertible 64x128 matrix M
    uint64_t rng = 0x123456789ABCDEF1ULL;
    uint64_t mat_rows[128], B_rows[64], t_rref = 0;
    for (;;) {
        for (int i = 0; i < 128; ++i) mat_rows[i] = sm64(rng += K_GOLDEN);
        if (build_rref(mat_rows, 0ULL, B_rows, &t_rref)) break;
    }

    // Plant a known secret seed inside BOTH linear and GOLDEN-strided windows!
    const uint64_t u_base = 0x00123456789ABC00ULL;
    const uint64_t secret_offset = 123456789ULL;
    const uint64_t u_secret_golden = (u_base + secret_offset * K_GOLDEN) + 0x8000000000000000ULL; // sibling j=2 in quartet!
    const uint64_t s_secret_golden = u_secret_golden ^ K_SILVER;

    uint64_t target_golden = eval_mat(mat_rows, sm64(u_secret_golden), sm64(u_secret_golden + K_GOLDEN));
    build_rref(mat_rows, target_golden, B_rows, &t_rref);

    // Sanity check RREF on CPU!
    {
        uint64_t xL = sm64_no31(u_secret_golden), xH = sm64_no31(u_secret_golden + K_GOLDEN);
        for (int i = 0; i < 64; ++i) {
            uint64_t lhs = ((xL >> i) & 1ULL) ^ (__builtin_popcountll(B_rows[i] & xH) & 1ULL);
            uint64_t rhs = (t_rref >> i) & 1ULL;
            if (lhs != rhs) { fprintf(stderr, "RREF CPU mismatch at bit %d!\n", i); return 1; }
        }
        printf("CPU RREF exactness verified on all 64 bits! Secret seed = 0x%016llx\n", (unsigned long long)s_secret_golden);
    }

    // Also plant a secret seed for linear baseline test
    const uint64_t s_base_lin = 0x0000000100000000ULL;
    const uint64_t s_secret_lin = s_base_lin + 12345678ULL;
    uint64_t target_lin = eval_mat(mat_rows, sm64(s_secret_lin ^ K_SILVER), sm64((s_secret_lin ^ K_SILVER) + K_GOLDEN));

    uint16_t lut16[10240], lut8[2048];
    build_lut16_6chunk(B_rows, lut16);
    build_lut16_8byte(B_rows, lut8);

    // OpenCL setup
    void *lib = dlopen("libOpenCL.so.1", RTLD_LAZY);
    cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = dlsym(lib, "clGetPlatformIDs");
    cl_int (*clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*) = dlsym(lib, "clGetDeviceIDs");
    cl_context (*clCreateContext)(const void*, cl_uint, const cl_device_id*, void*, void*, cl_int*) = dlsym(lib, "clCreateContext");
    cl_command_queue (*clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*) = dlsym(lib, "clCreateCommandQueue");
    cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = dlsym(lib, "clCreateProgramWithSource");
    cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*) = dlsym(lib, "clBuildProgram");
    cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*) = dlsym(lib, "clGetProgramBuildInfo");
    cl_kernel (*clCreateKernel)(cl_program, const char*, cl_int*) = dlsym(lib, "clCreateKernel");
    cl_mem (*clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*) = dlsym(lib, "clCreateBuffer");
    cl_int (*clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = dlsym(lib, "clSetKernelArg");
    cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const void*, void*) = dlsym(lib, "clEnqueueNDRangeKernel");
    cl_int (*clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const void*, void*) = dlsym(lib, "clEnqueueWriteBuffer");
    cl_int (*clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const void*, void*) = dlsym(lib, "clEnqueueReadBuffer");
    cl_int (*clFinish)(cl_command_queue) = dlsym(lib, "clFinish");

    cl_platform_id plat; cl_device_id dev; cl_int err;
    clGetPlatformIDs(1, &plat, NULL);
    clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err);

    FILE *fk = fopen(cl_path, "rb");
    fseek(fk, 0, SEEK_END); size_t klen = ftell(fk); fseek(fk, 0, SEEK_SET);
    char *ksrc = malloc(klen + 1); fread(ksrc, 1, klen, fk); ksrc[klen] = 0; fclose(fk);
    const char *srcs[1] = { ksrc };
    cl_program prog = clCreateProgramWithSource(ctx, 1, srcs, &klen, &err);
    err = clBuildProgram(prog, 1, &dev, "", NULL, NULL);
    if (err != 0) {
        size_t lsz = 0; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &lsz);
        char *log = malloc(lsz + 1); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, lsz, log, NULL);
        log[lsz] = 0; fprintf(stderr, "Build error %d:\n%s\n", err, log); return 1;
    }

    cl_mem d_mat = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(mat_rows), mat_rows, &err);
    cl_mem d_B   = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(B_rows), B_rows, &err);
    cl_mem d_l16 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(lut16), lut16, &err);
    cl_mem d_l8  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(lut8), lut8, &err);
    cl_mem d_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 64 * sizeof(uint64_t), NULL, &err);
    cl_mem d_cnt = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(uint32_t), NULL, &err);

    const size_t lsz = 256;
    const size_t gsz = 1UL << 20; // 1M threads
    uint64_t found[64]; uint32_t cnt = 0, zero = 0;

    // 1. Benchmark V0: Baseline (1B seeds = 1M threads x 1024 steps)
    double base_bps = 0.0;
    {
        cl_kernel k = clCreateKernel(prog, "k_baseline", &err);
        uint32_t steps = 256; // 268M seeds per dispatch x 4 = 1.07B seeds
        clEnqueueWriteBuffer(q, d_cnt, 1, 0, 4, &zero, 0, NULL, NULL);
        clSetKernelArg(k, 0, 8, &s_base_lin);
        clSetKernelArg(k, 1, 4, &steps);
        clSetKernelArg(k, 2, sizeof(cl_mem), &d_mat);
        clSetKernelArg(k, 3, 8, &target_lin);
        clSetKernelArg(k, 4, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 5, sizeof(cl_mem), &d_cnt);
        // Warmup + verify secret seed!
        clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        clFinish(q);
        clEnqueueReadBuffer(q, d_cnt, 1, 0, 4, &cnt, 0, NULL, NULL);
        clEnqueueReadBuffer(q, d_out, 1, 0, 64*8, found, 0, NULL, NULL);
        int ok = (cnt >= 1 && found[0] == s_secret_lin);

        double t0 = now_s();
        for (int r = 0; r < 6; ++r) {
            clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        }
        clFinish(q);
        double dt = now_s() - t0;
        double seeds = 6.0 * (double)gsz * steps;
        base_bps = seeds / dt / 1e9;
        printf("[V0 BASELINE   ] %.2f B seeds/s | Score = 64.00 | verify=%s (cnt=%u)\n", base_bps, ok ? "PASS" : "FAIL", cnt);
    }

    // Helper for V1..V4 (secret is at u_base + secret_offset*G + j*2^62; for V1/V2 search starting at u_base + 0x8000...UL!)
    uint64_t u_base_s2 = u_base + 0x8000000000000000ULL;

    // 2. Benchmark V1: RREF + GOLDEN + 14-op PTX + 1-POPC/row
    {
        cl_kernel k = clCreateKernel(prog, "k_rref_popc", &err);
        uint32_t steps = 2048; // 2.15B seeds/dispatch
        clEnqueueWriteBuffer(q, d_cnt, 1, 0, 4, &zero, 0, NULL, NULL);
        clSetKernelArg(k, 0, 8, &u_base_s2);
        clSetKernelArg(k, 1, 4, &steps);
        clSetKernelArg(k, 2, sizeof(cl_mem), &d_B);
        clSetKernelArg(k, 3, 8, &t_rref);
        clSetKernelArg(k, 4, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 5, sizeof(cl_mem), &d_cnt);
        clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        clFinish(q);
        clEnqueueReadBuffer(q, d_cnt, 1, 0, 4, &cnt, 0, NULL, NULL);
        clEnqueueReadBuffer(q, d_out, 1, 0, 64*8, found, 0, NULL, NULL);
        int ok = (cnt >= 1 && found[0] == s_secret_golden);

        double t0 = now_s();
        for (int r = 0; r < 10; ++r) clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        clFinish(q);
        double dt = now_s() - t0;
        double bps = (10.0 * (double)gsz * steps) / dt / 1e9;
        printf("[V1 RREF+POPC  ] %.2f B seeds/s | %.2fx vs Base | Score = %.2f | verify=%s (cnt=%u)\n",
               bps, bps / base_bps, 64.0 - log2(bps / base_bps), ok ? "PASS" : "FAIL", cnt);
    }

    // 3. Benchmark V2: RREF + GOLDEN + 14-op PTX + 20 KiB SMEM 6-chunk 16-bit LUT
    {
        cl_kernel k = clCreateKernel(prog, "k_rref_smem16", &err);
        uint32_t steps = 2048;
        clEnqueueWriteBuffer(q, d_cnt, 1, 0, 4, &zero, 0, NULL, NULL);
        clSetKernelArg(k, 0, 8, &u_base_s2);
        clSetKernelArg(k, 1, 4, &steps);
        clSetKernelArg(k, 2, sizeof(cl_mem), &d_l16);
        clSetKernelArg(k, 3, sizeof(cl_mem), &d_B);
        clSetKernelArg(k, 4, 8, &t_rref);
        clSetKernelArg(k, 5, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 6, sizeof(cl_mem), &d_cnt);
        clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        clFinish(q);
        clEnqueueReadBuffer(q, d_cnt, 1, 0, 4, &cnt, 0, NULL, NULL);
        clEnqueueReadBuffer(q, d_out, 1, 0, 64*8, found, 0, NULL, NULL);
        int ok = (cnt >= 1 && found[0] == s_secret_golden);

        double t0 = now_s();
        for (int r = 0; r < 10; ++r) clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        clFinish(q);
        double dt = now_s() - t0;
        double bps = (10.0 * (double)gsz * steps) / dt / 1e9;
        printf("[V2 SMEM-11b   ] %.2f B seeds/s | %.2fx vs Base | Score = %.2f | verify=%s (cnt=%u)\n",
               bps, bps / base_bps, 64.0 - log2(bps / base_bps), ok ? "PASS" : "FAIL", cnt);
    }

    // 4. Benchmark V3: V2 + 2^62 Quartet Sharing (4 seeds/step)
    {
        cl_kernel k = clCreateKernel(prog, "k_rref_smem16_q4", &err);
        uint32_t steps = 1024; // 4.29B seeds/dispatch
        clEnqueueWriteBuffer(q, d_cnt, 1, 0, 4, &zero, 0, NULL, NULL);
        clSetKernelArg(k, 0, 8, &u_base);
        clSetKernelArg(k, 1, 4, &steps);
        clSetKernelArg(k, 2, sizeof(cl_mem), &d_l16);
        clSetKernelArg(k, 3, sizeof(cl_mem), &d_B);
        clSetKernelArg(k, 4, 8, &t_rref);
        clSetKernelArg(k, 5, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 6, sizeof(cl_mem), &d_cnt);
        clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        clFinish(q);
        clEnqueueReadBuffer(q, d_cnt, 1, 0, 4, &cnt, 0, NULL, NULL);
        clEnqueueReadBuffer(q, d_out, 1, 0, 64*8, found, 0, NULL, NULL);
        int ok = (cnt >= 1 && found[0] == s_secret_golden);

        double t0 = now_s();
        for (int r = 0; r < 10; ++r) clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        clFinish(q);
        double dt = now_s() - t0;
        double bps = (10.0 * (double)gsz * steps * 4.0) / dt / 1e9;
        printf("[V3 SMEM11b+Q4 ] %.2f B seeds/s | %.2fx vs Base | Score = %.2f | verify=%s (cnt=%u)\n",
               bps, bps / base_bps, 64.0 - log2(bps / base_bps), ok ? "PASS" : "FAIL", cnt);
    }

    // 5. Benchmark V4: 4 KiB 8-byte SMEM + 2^62 Quartet Sharing
    {
        cl_kernel k = clCreateKernel(prog, "k_rref_smem8_q4", &err);
        uint32_t steps = 1024;
        clEnqueueWriteBuffer(q, d_cnt, 1, 0, 4, &zero, 0, NULL, NULL);
        clSetKernelArg(k, 0, 8, &u_base);
        clSetKernelArg(k, 1, 4, &steps);
        clSetKernelArg(k, 2, sizeof(cl_mem), &d_l8);
        clSetKernelArg(k, 3, sizeof(cl_mem), &d_B);
        clSetKernelArg(k, 4, 8, &t_rref);
        clSetKernelArg(k, 5, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 6, sizeof(cl_mem), &d_cnt);
        clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        clFinish(q);
        clEnqueueReadBuffer(q, d_cnt, 1, 0, 4, &cnt, 0, NULL, NULL);
        clEnqueueReadBuffer(q, d_out, 1, 0, 64*8, found, 0, NULL, NULL);
        int ok = (cnt >= 1 && found[0] == s_secret_golden);

        double t0 = now_s();
        for (int r = 0; r < 10; ++r) clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        clFinish(q);
        double dt = now_s() - t0;
        double bps = (10.0 * (double)gsz * steps * 4.0) / dt / 1e9;
        printf("[V4 SMEM8b+Q4  ] %.2f B seeds/s | %.2fx vs Base | Score = %.2f | verify=%s (cnt=%u)\n",
               bps, bps / base_bps, 64.0 - log2(bps / base_bps), ok ? "PASS" : "FAIL", cnt);
    }

    return 0;
}
