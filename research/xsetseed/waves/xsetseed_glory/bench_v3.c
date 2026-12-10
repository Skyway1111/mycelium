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

static void build_luts(const uint64_t B_rows[64], uint16_t l11_16[10240], uint32_t l11_32[10240], uint16_t l13_16[36864]) {
    uint32_t col32[64];
    for (int b = 0; b < 64; ++b) {
        uint32_t m = 0;
        for (int r = 0; r < 32; ++r) if ((B_rows[r] >> b) & 1ULL) m |= (1U << r);
        col32[b] = m;
    }
    int s11[6] = {0,11,22,32,43,54}, w11[6] = {11,11,10,11,11,10}, o11[6] = {0,2048,4096,5120,7168,9216};
    for (int c = 0; c < 6; ++c) {
        int n = 1 << w11[c];
        l11_32[o11[c]] = 0; l11_16[o11[c]] = 0;
        for (int v = 1; v < n; ++v) {
            int lsb = __builtin_ctz(v);
            uint32_t val = l11_32[o11[c] + (v & (v - 1))] ^ col32[s11[c] + lsb];
            l11_32[o11[c] + v] = val;
            l11_16[o11[c] + v] = (uint16_t)val;
        }
    }
    int s13[5] = {0,13,26,39,52}, w13[5] = {13,13,13,13,12}, o13[5] = {0,8192,16384,24576,32768};
    for (int c = 0; c < 5; ++c) {
        int n = 1 << w13[c];
        l13_16[o13[c]] = 0;
        for (int v = 1; v < n; ++v) {
            int lsb = __builtin_ctz(v);
            l13_16[o13[c] + v] = l13_16[o13[c] + (v & (v - 1))] ^ (uint16_t)col32[s13[c] + lsb];
        }
    }
}

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    const char *cl_path = argv[1];
    double base_bps = 4.44;
    uint64_t rng = 0x123456789ABCDEF1ULL, mat_rows[128], B_rows[64], t_rref = 0;
    for (;;) {
        for (int i = 0; i < 128; ++i) mat_rows[i] = sm64(rng += K_GOLDEN);
        if (build_rref(mat_rows, 0ULL, B_rows, &t_rref)) break;
    }
    const uint64_t u_base = 0x00123456789ABC00ULL;
    const uint64_t u_secret = (u_base + 123456789ULL * K_GOLDEN) + 0x8000000000000000ULL;
    const uint64_t s_secret = u_secret ^ K_SILVER;
    uint64_t target = eval_mat(mat_rows, sm64(u_secret), sm64(u_secret + K_GOLDEN));
    build_rref(mat_rows, target, B_rows, &t_rref);

    uint16_t *l11_16 = malloc(10240 * 2); uint32_t *l11_32 = malloc(10240 * 4); uint16_t *l13_16 = malloc(36864 * 2);
    build_luts(B_rows, l11_16, l11_32, l13_16);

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
    cl_mem d_l11_32 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 10240*4, l11_32, &err);
    cl_mem d_l13_16 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 36864*2, l13_16, &err);
    cl_mem d_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 64*8, NULL, &err);
    cl_mem d_cnt = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 4, NULL, &err);

    const size_t gsz = 1UL << 20;
    uint64_t found[64]; uint32_t cnt = 0, zero = 0;
    uint32_t steps = 2048; // 4.29B seeds/dispatch

    struct { const char *name; const char *kname; cl_mem lut; size_t lsz; } tests[] = {
        {"V10 Q2+11b-u16 (lsz=256) ", "k_v10_q2_11_u16", d_l11_16, 256},
        {"V10 Q2+11b-u16 (lsz=512) ", "k_v10_q2_11_u16", d_l11_16, 512},
        {"V10 Q2+11b-u16 (lsz=1024)", "k_v10_q2_11_u16", d_l11_16, 1024},
        {"V11 Q2+13b-u16 (lsz=512) ", "k_v11_q2_13_u16", d_l13_16, 512},
        {"V11 Q2+13b-u16 (lsz=1024)", "k_v11_q2_13_u16", d_l13_16, 1024},
        {"V12 Q2+11b-u32 (lsz=256) ", "k_v12_q2_11_u32", d_l11_32, 256},
        {"V12 Q2+11b-u32 (lsz=512) ", "k_v12_q2_11_u32", d_l11_32, 512},
        {"V12 Q2+11b-u32 (lsz=1024)", "k_v12_q2_11_u32", d_l11_32, 1024},
    };
    for (int t = 0; t < 8; ++t) {
        cl_kernel k = clCreateKernel(prog, tests[t].kname, &err);
        clEnqueueWriteBuffer(q, d_cnt, 1, 0, 4, &zero, 0, NULL, NULL);
        clSetKernelArg(k, 0, 8, &u_base);
        clSetKernelArg(k, 1, 4, &steps);
        clSetKernelArg(k, 2, sizeof(cl_mem), &tests[t].lut);
        clSetKernelArg(k, 3, sizeof(cl_mem), &d_B);
        clSetKernelArg(k, 4, 8, &t_rref);
        clSetKernelArg(k, 5, sizeof(cl_mem), &d_out);
        clSetKernelArg(k, 6, sizeof(cl_mem), &d_cnt);
        err = clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &tests[t].lsz, 0, NULL, NULL);
        if (err != 0) { printf("[%s] LAUNCH ERR %d\n", tests[t].name, err); continue; }
        clFinish(q);
        clEnqueueReadBuffer(q, d_cnt, 1, 0, 4, &cnt, 0, NULL, NULL);
        clEnqueueReadBuffer(q, d_out, 1, 0, 64*8, found, 0, NULL, NULL);
        int ok = (cnt >= 1 && found[0] == s_secret);

        double t0 = now_s();
        for (int r = 0; r < 12; ++r) clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &tests[t].lsz, 0, NULL, NULL);
        clFinish(q);
        double dt = now_s() - t0;
        double bps = (12.0 * (double)gsz * steps * 2.0) / dt / 1e9;
        printf("[%s] %6.2f B seeds/s | %6.2fx vs Base | Score = %5.2f | verify=%s (cnt=%u)\n",
               tests[t].name, bps, bps / base_bps, 64.0 - log2(bps / base_bps), ok ? "PASS" : "FAIL", cnt);
    }
    return 0;
}
