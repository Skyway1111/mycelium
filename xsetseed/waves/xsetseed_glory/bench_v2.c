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
typedef void *cl_command_queue; typedef void *cl_program; typedef void *cl_kernel; typedef void *cl_mem;
typedef cl_ulong cl_device_type; typedef cl_ulong cl_mem_flags; typedef cl_ulong cl_command_queue_properties;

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
static int build_rref(const uint64_t mat_rows[128], uint64_t target, uint64_t B_rows[64], uint64_t *t_rref) {
    uint64_t colL[64], colH[64];
    for (int b = 0; b < 64; ++b) {
        uint64_t cL = mat_rows[63 - b], cH = mat_rows[127 - b];
        if (b >= 31) { cL ^= mat_rows[63 - (b - 31)]; cH ^= mat_rows[127 - (b - 31)]; }
        colL[b] = cL; colH[b] = cH;
    }
    uint64_t ML[64], MH[64]; uint8_t rhs[64];
    for (int i = 0; i < 64; ++i) {
        uint64_t ml = 0, mh = 0;
        for (int b = 0; b < 64; ++b) {
            if ((colL[b] >> i) & 1ULL) ml |= (1ULL << b);
            if ((colH[b] >> i) & 1ULL) mh |= (1ULL << b);
        }
        ML[i] = ml; MH[i] = mh; rhs[i] = (uint8_t)((target >> i) & 1ULL);
    }
    for (int col = 0; col < 64; ++col) {
        int piv = -1;
        for (int r = col; r < 64; ++r) if ((ML[r] >> col) & 1ULL) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != col) {
            uint64_t t; uint8_t tr;
            t = ML[col]; ML[col] = ML[piv]; ML[piv] = t;
            t = MH[col]; MH[col] = MH[piv]; MH[piv] = t;
            tr = rhs[col]; rhs[col] = rhs[piv]; rhs[piv] = tr;
        }
        for (int r = 0; r < 64; ++r)
            if (r != col && ((ML[r] >> col) & 1ULL)) { ML[r] ^= ML[col]; MH[r] ^= MH[col]; rhs[r] ^= rhs[col]; }
    }
    uint64_t tr = 0;
    for (int i = 0; i < 64; ++i) { B_rows[i] = MH[i]; if (rhs[i]) tr |= (1ULL << i); }
    *t_rref = tr;
    return 1;
}

static void build_luts(const uint64_t B_rows[64], uint16_t lut11_u16[10240], uint8_t lut11_u8[10240], uint16_t lut13_u16[36864], uint8_t lut13_u8[36864]) {
    uint16_t col16[64];
    for (int b = 0; b < 64; ++b) {
        uint16_t m = 0;
        for (int r = 0; r < 16; ++r) if ((B_rows[r] >> b) & 1ULL) m |= (uint16_t)(1U << r);
        col16[b] = m;
    }
    int s11[6] = {0,11,22,32,43,54}, w11[6] = {11,11,10,11,11,10}, o11[6] = {0,2048,4096,5120,7168,9216};
    for (int c = 0; c < 6; ++c) {
        int n = 1 << w11[c];
        lut11_u16[o11[c]] = 0; lut11_u8[o11[c]] = 0;
        for (int v = 1; v < n; ++v) {
            int lsb = __builtin_ctz(v);
            uint16_t val = lut11_u16[o11[c] + (v & (v - 1))] ^ col16[s11[c] + lsb];
            lut11_u16[o11[c] + v] = val;
            lut11_u8[o11[c] + v] = (uint8_t)val;
        }
    }
    int s13[5] = {0,13,26,39,52}, w13[5] = {13,13,13,13,12}, o13[5] = {0,8192,16384,24576,32768};
    for (int c = 0; c < 5; ++c) {
        int n = 1 << w13[c];
        lut13_u16[o13[c]] = 0; lut13_u8[o13[c]] = 0;
        for (int v = 1; v < n; ++v) {
            int lsb = __builtin_ctz(v);
            uint16_t val = lut13_u16[o13[c] + (v & (v - 1))] ^ col16[s13[c] + lsb];
            lut13_u16[o13[c] + v] = val;
            lut13_u8[o13[c] + v] = (uint8_t)val;
        }
    }
}

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    const char *cl_path = argv[1];
    double base_bps = 4.44; // Measured exact V0 baseline on this RTX 5080

    uint64_t rng = 0x123456789ABCDEF1ULL, mat_rows[128], B_rows[64], t_rref = 0;
    for (;;) {
        for (int i = 0; i < 128; ++i) mat_rows[i] = sm64(rng += K_GOLDEN);
        if (build_rref(mat_rows, 0ULL, B_rows, &t_rref)) break;
    }
    const uint64_t u_base = 0x00123456789ABC00ULL;
    const uint64_t u_secret = (u_base + 123456789ULL * K_GOLDEN) + 0x8000000000000000ULL; // sibling 1 of Q2!
    const uint64_t s_secret = u_secret ^ K_SILVER;
    uint64_t target = eval_mat(mat_rows, sm64(u_secret), sm64(u_secret + K_GOLDEN));
    build_rref(mat_rows, target, B_rows, &t_rref);

    uint16_t *l11_16 = malloc(10240 * 2); uint8_t *l11_8 = malloc(10240);
    uint16_t *l13_16 = malloc(36864 * 2); uint8_t *l13_8 = malloc(36864);
    build_luts(B_rows, l11_16, l11_8, l13_16, l13_8);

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
    clGetPlatformIDs(1, &plat, NULL); clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err);

    FILE *fk = fopen(cl_path, "rb"); fseek(fk, 0, SEEK_END); size_t klen = ftell(fk); fseek(fk, 0, SEEK_SET);
    char *ksrc = malloc(klen + 1); fread(ksrc, 1, klen, fk); ksrc[klen] = 0; fclose(fk);
    const char *srcs[1] = { ksrc };
    cl_program prog = clCreateProgramWithSource(ctx, 1, srcs, &klen, &err);
    err = clBuildProgram(prog, 1, &dev, "", NULL, NULL);
    if (err != 0) {
        size_t lsz = 0; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &lsz);
        char *log = malloc(lsz + 1); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, lsz, log, NULL);
        log[lsz] = 0; fprintf(stderr, "Build error %d:\n%s\n", err, log); return 1;
    }

    cl_mem d_B = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(B_rows), B_rows, &err);
    cl_mem d_l11_16 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 10240*2, l11_16, &err);
    cl_mem d_l11_8  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 10240, l11_8, &err);
    cl_mem d_l13_16 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 36864*2, l13_16, &err);
    cl_mem d_l13_8  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 36864, l13_8, &err);
    cl_mem d_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 64*8, NULL, &err);
    cl_mem d_cnt = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 4, NULL, &err);

    const size_t lsz = 256, gsz = 1UL << 20;
    uint64_t found[64]; uint32_t cnt = 0, zero = 0;
    uint64_t u_s1 = u_base + 0x8000000000000000ULL;

    struct { const char *name; const char *kname; cl_mem lut; uint64_t u0; uint32_t steps; int mult; } tests[] = {
        {"V5 SMEM13-u8     ", "k_smem13_u8",    d_l13_8,  u_s1,   2048, 1},
        {"V6 SMEM13-u16    ", "k_smem13_u16",   d_l13_16, u_s1,   2048, 1},
        {"V7 Q2+SMEM11-u16 ", "k_q2_smem11_u16",d_l11_16, u_base, 1024, 2},
        {"V8 Q2+SMEM13-u8  ", "k_q2_smem13_u8", d_l13_8,  u_base, 1024, 2},
        {"V9 Q2+SMEM11-u8  ", "k_q2_smem11_u8", d_l11_8,  u_base, 1024, 2},
    };
    for (int t = 0; t < 5; ++t) {
        cl_kernel k = clCreateKernel(prog, tests[t].kname, &err);
        clEnqueueWriteBuffer(q, d_cnt, 1, 0, 4, &zero, 0, NULL, NULL);
        clSetKernelArg(k, 0, 8, &tests[t].u0);
        clSetKernelArg(k, 1, 4, &tests[t].steps);
        clSetKernelArg(k, 2, sizeof(cl_mem), &tests[t].lut);
        clSetKernelArg(k, 3, sizeof(cl_mem), &d_B);
        clSetKernelArg(k, 4, 8, &t_rref);
        clSetKernelArg(k, 5, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 6, sizeof(cl_mem), &d_cnt);
        clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        clFinish(q);
        clEnqueueReadBuffer(q, d_cnt, 1, 0, 4, &cnt, 0, NULL, NULL);
        clEnqueueReadBuffer(q, d_out, 1, 0, 64*8, found, 0, NULL, NULL);
        int ok = (cnt >= 1 && found[0] == s_secret);

        double t0 = now_s();
        for (int r = 0; r < 15; ++r) clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
        clFinish(q);
        double dt = now_s() - t0;
        double bps = (15.0 * (double)gsz * tests[t].steps * tests[t].mult) / dt / 1e9;
        printf("[%s] %6.2f B seeds/s | %6.2fx vs Base | Score = %5.2f | verify=%s (cnt=%u)\n",
               tests[t].name, bps, bps / base_bps, 64.0 - log2(bps / base_bps), ok ? "PASS" : "FAIL", cnt);
    }
    return 0;
}
