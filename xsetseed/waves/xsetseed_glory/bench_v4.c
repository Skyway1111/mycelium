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

static void build_chunk_u16(const uint32_t col32[64], int start_bit, int width, uint16_t xor_init, uint16_t *dst) {
    int n = 1 << width;
    dst[0] = xor_init;
    for (int v = 1; v < n; ++v) {
        int lsb = __builtin_ctz(v);
        dst[v] = dst[v & (v - 1)] ^ (uint16_t)col32[start_bit + lsb];
    }
}
static void build_chunk_u8(const uint32_t col32[64], int start_bit, int width, uint8_t xor_init, uint8_t *dst) {
    int n = 1 << width;
    dst[0] = xor_init;
    for (int v = 1; v < n; ++v) {
        int lsb = __builtin_ctz(v);
        dst[v] = dst[v & (v - 1)] ^ (uint8_t)col32[start_bit + lsb];
    }
}
static void build_chunk_u32(const uint32_t col32[64], int start_bit, int width, uint32_t xor_init, uint32_t *dst) {
    int n = 1 << width;
    dst[0] = xor_init;
    for (int v = 1; v < n; ++v) {
        int lsb = __builtin_ctz(v);
        dst[v] = dst[v & (v - 1)] ^ col32[start_bit + lsb];
    }
}

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

int main(void) {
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

    uint32_t col32[64];
    for (int b = 0; b < 64; ++b) {
        uint32_t m = 0;
        for (int r = 0; r < 32; ++r) if ((B_rows[r] >> b) & 1ULL) m |= (1U << r);
        col32[b] = m;
    }

    // 1) lut13_u16 (13+13+13+13+12) with t16 folded into L0
    uint16_t *l13_u16 = malloc(36864 * 2);
    build_chunk_u16(col32, 0,  13, (uint16_t)t_rref, l13_u16 + 0);
    build_chunk_u16(col32, 13, 13, 0,                l13_u16 + 8192);
    build_chunk_u16(col32, 26, 13, 0,                l13_u16 + 16384);
    build_chunk_u16(col32, 39, 13, 0,                l13_u16 + 24576);
    build_chunk_u16(col32, 52, 12, 0,                l13_u16 + 32768);

    // 2) lut54_u16 (14+14+13+13) with t16 folded into L0 + shfl2 (5+5) + col16[10]
    uint16_t *l54_u16 = malloc(49152 * 2);
    build_chunk_u16(col32, 0,  14, (uint16_t)t_rref, l54_u16 + 0);
    build_chunk_u16(col32, 14, 14, 0,                l54_u16 + 16384);
    build_chunk_u16(col32, 28, 13, 0,                l54_u16 + 32768);
    build_chunk_u16(col32, 41, 13, 0,                l54_u16 + 40960);
    uint32_t shfl2[64];
    build_chunk_u32(col32, 54, 5, 0, shfl2 + 0);
    build_chunk_u32(col32, 59, 5, 0, shfl2 + 32);
    uint32_t col16_10[10];
    for (int i = 0; i < 10; ++i) col16_10[i] = col32[54 + i] & 0xFFFFU;

    // 3) lut58_u8 (15+15+14+14) with t8 folded into L0 + col8_6[6]
    uint8_t *l58_u8 = malloc(98304);
    build_chunk_u8(col32, 0,  15, (uint8_t)t_rref, l58_u8 + 0);
    build_chunk_u8(col32, 15, 15, 0,               l58_u8 + 32768);
    build_chunk_u8(col32, 30, 14, 0,               l58_u8 + 65536);
    build_chunk_u8(col32, 44, 14, 0,               l58_u8 + 81920);
    uint32_t col8_6[6];
    for (int i = 0; i < 6; ++i) col8_6[i] = col32[58 + i] & 0xFFU;

    // 4) lut45_u8 (15+15+15) with t8 folded into L0 + col8_19[19] + shfl3[96] + col8_4[4]
    uint8_t *l45_u8 = malloc(98304);
    build_chunk_u8(col32, 0,  15, (uint8_t)t_rref, l45_u8 + 0);
    build_chunk_u8(col32, 15, 15, 0,               l45_u8 + 32768);
    build_chunk_u8(col32, 30, 15, 0,               l45_u8 + 65536);
    uint32_t col8_19[19];
    for (int i = 0; i < 19; ++i) col8_19[i] = col32[45 + i] & 0xFFU;
    uint32_t shfl3[96];
    build_chunk_u32(col32, 45, 5, 0, shfl3 + 0);
    build_chunk_u32(col32, 50, 5, 0, shfl3 + 32);
    build_chunk_u32(col32, 55, 5, 0, shfl3 + 64);
    uint32_t col8_4[4];
    for (int i = 0; i < 4; ++i) col8_4[i] = col32[60 + i] & 0xFFU;

    // 5) shfl13 (12x5 + 4 = 64 bits, 32-bit filter) with t32 folded into T0
    uint32_t shfl13[13 * 32];
    memset(shfl13, 0, sizeof(shfl13));
    for (int c = 0; c < 12; ++c)
        build_chunk_u32(col32, c * 5, 5, c == 0 ? (uint32_t)t_rref : 0U, shfl13 + c * 32);
    build_chunk_u32(col32, 60, 4, 0U, shfl13 + 12 * 32);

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
    cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const void*, void*) = dlsym(lib, "clEnqueueNDRangeKernel");
    cl_int (*clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const void*, void*) = dlsym(lib, "clEnqueueWriteBuffer");
    cl_int (*clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const void*, void*) = dlsym(lib, "clEnqueueReadBuffer");
    cl_int (*clFinish)(cl_command_queue) = dlsym(lib, "clFinish");

    cl_platform_id plat; cl_device_id dev; cl_int err;
    clGetPlatformIDs(1, &plat, NULL); clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err);

    FILE *fk = fopen("kernels_v4.cl", "rb"); fseek(fk, 0, SEEK_END); size_t klen = ftell(fk); fseek(fk, 0, SEEK_SET);
    char *ksrc = malloc(klen + 1); fread(ksrc, 1, klen, fk); ksrc[klen] = 0; fclose(fk);
    const char *srcs[1] = { ksrc };
    cl_program prog = clCreateProgramWithSource(ctx, 1, srcs, &klen, &err);
    err = clBuildProgram(prog, 1, &dev, "-cl-nv-verbose", NULL, NULL);
    size_t lsz_log = 0; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &lsz_log);
    char *log = malloc(lsz_log + 1); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, lsz_log, log, NULL); log[lsz_log] = 0;
    if (err != 0) { fprintf(stderr, "Build error %d:\n%s\n", err, log); return 1; }
    printf("=== ptxas ===\n%s\n", log);

    cl_mem d_B = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(B_rows), B_rows, &err);
    cl_mem d_l13_u16 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 36864*2, l13_u16, &err);
    cl_mem d_l54_u16 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 49152*2, l54_u16, &err);
    cl_mem d_shfl2   = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(shfl2), shfl2, &err);
    cl_mem d_col16   = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(col16_10), col16_10, &err);
    cl_mem d_l58_u8  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 98304, l58_u8, &err);
    cl_mem d_col8_6  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(col8_6), col8_6, &err);
    cl_mem d_l45_u8  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 98304, l45_u8, &err);
    cl_mem d_col8_19 = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(col8_19), col8_19, &err);
    cl_mem d_shfl3   = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(shfl3), shfl3, &err);
    cl_mem d_col8_4  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(col8_4), col8_4, &err);
    cl_mem d_shfl13  = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(shfl13), shfl13, &err);
    cl_mem d_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 64*8, NULL, &err);
    cl_mem d_cnt = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 4, NULL, &err);

    uint64_t found[64]; uint32_t cnt = 0, zero = 0;
    uint32_t steps = 2048;

    #define RUN_BENCH(LABEL, KNAME, LSZ, SETARGS) do { \
        size_t lsz = (LSZ); \
        size_t gsz = ((1UL << 20) / lsz) * lsz; \
        cl_kernel k = clCreateKernel(prog, (KNAME), &err); \
        clEnqueueWriteBuffer(q, d_cnt, 1, 0, 4, &zero, 0, NULL, NULL); \
        SETARGS; \
        err = clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL); \
        if (err != 0) { printf("[%-30s] LAUNCH ERR %d\n", (LABEL), err); break; } \
        clFinish(q); \
        clEnqueueReadBuffer(q, d_cnt, 1, 0, 4, &cnt, 0, NULL, NULL); \
        clEnqueueReadBuffer(q, d_out, 1, 0, 64*8, found, 0, NULL, NULL); \
        int ok = (cnt >= 1 && found[0] == s_secret); \
        double t0 = now_s(); \
        for (int r = 0; r < 12; ++r) clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL); \
        clFinish(q); \
        double dt = now_s() - t0; \
        double bps = (12.0 * (double)gsz * steps * 2.0) / dt / 1e9; \
        printf("[%-30s] %6.2f B seeds/s | %6.2fx | Score = %5.2f | verify=%s (cnt=%u)\n", \
               (LABEL), bps, bps / base_bps, 64.0 - log2(bps / base_bps), ok ? "PASS" : "FAIL", cnt); \
    } while(0)

    RUN_BENCH("V11_opt 5L-72K u16 (lsz=384)", "k_v11_opt", 384, {
        clSetKernelArg(k,0,8,&u_base); clSetKernelArg(k,1,4,&steps);
        clSetKernelArg(k,2,sizeof(cl_mem),&d_l13_u16); clSetKernelArg(k,3,sizeof(cl_mem),&d_B);
        clSetKernelArg(k,4,8,&t_rref); clSetKernelArg(k,5,sizeof(cl_mem),&d_out); clSetKernelArg(k,6,sizeof(cl_mem),&d_cnt);
    });
    RUN_BENCH("V11_opt 5L-72K u16 (lsz=512)", "k_v11_opt", 512, {
        clSetKernelArg(k,0,8,&u_base); clSetKernelArg(k,1,4,&steps);
        clSetKernelArg(k,2,sizeof(cl_mem),&d_l13_u16); clSetKernelArg(k,3,sizeof(cl_mem),&d_B);
        clSetKernelArg(k,4,8,&t_rref); clSetKernelArg(k,5,sizeof(cl_mem),&d_out); clSetKernelArg(k,6,sizeof(cl_mem),&d_cnt);
    });
    RUN_BENCH("V11_opt 5L-72K u16 (lsz=768)", "k_v11_opt", 768, {
        clSetKernelArg(k,0,8,&u_base); clSetKernelArg(k,1,4,&steps);
        clSetKernelArg(k,2,sizeof(cl_mem),&d_l13_u16); clSetKernelArg(k,3,sizeof(cl_mem),&d_B);
        clSetKernelArg(k,4,8,&t_rref); clSetKernelArg(k,5,sizeof(cl_mem),&d_out); clSetKernelArg(k,6,sizeof(cl_mem),&d_cnt);
    });

    RUN_BENCH("V13_shfl 4L-96K+2SHFL (512)", "k_v13_shfl", 512, {
        clSetKernelArg(k,0,8,&u_base); clSetKernelArg(k,1,4,&steps);
        clSetKernelArg(k,2,sizeof(cl_mem),&d_l54_u16); clSetKernelArg(k,3,sizeof(cl_mem),&d_shfl2);
        clSetKernelArg(k,4,sizeof(cl_mem),&d_B); clSetKernelArg(k,5,8,&t_rref);
        clSetKernelArg(k,6,sizeof(cl_mem),&d_out); clSetKernelArg(k,7,sizeof(cl_mem),&d_cnt);
    });
    RUN_BENCH("V13_shfl 4L-96K+2SHFL (768)", "k_v13_shfl", 768, {
        clSetKernelArg(k,0,8,&u_base); clSetKernelArg(k,1,4,&steps);
        clSetKernelArg(k,2,sizeof(cl_mem),&d_l54_u16); clSetKernelArg(k,3,sizeof(cl_mem),&d_shfl2);
        clSetKernelArg(k,4,sizeof(cl_mem),&d_B); clSetKernelArg(k,5,8,&t_rref);
        clSetKernelArg(k,6,sizeof(cl_mem),&d_out); clSetKernelArg(k,7,sizeof(cl_mem),&d_cnt);
    });

    RUN_BENCH("V13_alu 4L-96K+10ALU (512)", "k_v13_alu", 512, {
        clSetKernelArg(k,0,8,&u_base); clSetKernelArg(k,1,4,&steps);
        clSetKernelArg(k,2,sizeof(cl_mem),&d_l54_u16); clSetKernelArg(k,3,sizeof(cl_mem),&d_col16);
        clSetKernelArg(k,4,sizeof(cl_mem),&d_B); clSetKernelArg(k,5,8,&t_rref);
        clSetKernelArg(k,6,sizeof(cl_mem),&d_out); clSetKernelArg(k,7,sizeof(cl_mem),&d_cnt);
    });
    RUN_BENCH("V13_alu 4L-96K+10ALU (768)", "k_v13_alu", 768, {
        clSetKernelArg(k,0,8,&u_base); clSetKernelArg(k,1,4,&steps);
        clSetKernelArg(k,2,sizeof(cl_mem),&d_l54_u16); clSetKernelArg(k,3,sizeof(cl_mem),&d_col16);
        clSetKernelArg(k,4,sizeof(cl_mem),&d_B); clSetKernelArg(k,5,8,&t_rref);
        clSetKernelArg(k,6,sizeof(cl_mem),&d_out); clSetKernelArg(k,7,sizeof(cl_mem),&d_cnt);
    });

    RUN_BENCH("V14_u8 4L-96K+6ALU (512)", "k_v14_u8_alu", 512, {
        clSetKernelArg(k,0,8,&u_base); clSetKernelArg(k,1,4,&steps);
        clSetKernelArg(k,2,sizeof(cl_mem),&d_l58_u8); clSetKernelArg(k,3,sizeof(cl_mem),&d_col8_6);
        clSetKernelArg(k,4,sizeof(cl_mem),&d_B); clSetKernelArg(k,5,8,&t_rref);
        clSetKernelArg(k,6,sizeof(cl_mem),&d_out); clSetKernelArg(k,7,sizeof(cl_mem),&d_cnt);
    });

    RUN_BENCH("V15_u8 3L-96K+19ALU (512)", "k_v15_3load_alu", 512, {
        clSetKernelArg(k,0,8,&u_base); clSetKernelArg(k,1,4,&steps);
        clSetKernelArg(k,2,sizeof(cl_mem),&d_l45_u8); clSetKernelArg(k,3,sizeof(cl_mem),&d_col8_19);
        clSetKernelArg(k,4,sizeof(cl_mem),&d_B); clSetKernelArg(k,5,8,&t_rref);
        clSetKernelArg(k,6,sizeof(cl_mem),&d_out); clSetKernelArg(k,7,sizeof(cl_mem),&d_cnt);
    });

    RUN_BENCH("V15b_u8 3L-96K+3SHFL+4A (512)", "k_v15_3load_shfl", 512, {
        clSetKernelArg(k,0,8,&u_base); clSetKernelArg(k,1,4,&steps);
        clSetKernelArg(k,2,sizeof(cl_mem),&d_l45_u8); clSetKernelArg(k,3,sizeof(cl_mem),&d_shfl3);
        clSetKernelArg(k,4,sizeof(cl_mem),&d_col8_4); clSetKernelArg(k,5,sizeof(cl_mem),&d_B);
        clSetKernelArg(k,6,8,&t_rref); clSetKernelArg(k,7,sizeof(cl_mem),&d_out); clSetKernelArg(k,8,sizeof(cl_mem),&d_cnt);
    });

    RUN_BENCH("V16_pure_shfl 13SHFL (256)", "k_v16_pure_shfl", 256, {
        clSetKernelArg(k,0,8,&u_base); clSetKernelArg(k,1,4,&steps);
        clSetKernelArg(k,2,sizeof(cl_mem),&d_shfl13); clSetKernelArg(k,3,sizeof(cl_mem),&d_B);
        clSetKernelArg(k,4,8,&t_rref); clSetKernelArg(k,5,sizeof(cl_mem),&d_out); clSetKernelArg(k,6,sizeof(cl_mem),&d_cnt);
    });
    RUN_BENCH("V16_pure_shfl 13SHFL (512)", "k_v16_pure_shfl", 512, {
        clSetKernelArg(k,0,8,&u_base); clSetKernelArg(k,1,4,&steps);
        clSetKernelArg(k,2,sizeof(cl_mem),&d_shfl13); clSetKernelArg(k,3,sizeof(cl_mem),&d_B);
        clSetKernelArg(k,4,8,&t_rref); clSetKernelArg(k,5,sizeof(cl_mem),&d_out); clSetKernelArg(k,6,sizeof(cl_mem),&d_cnt);
    });
    return 0;
}
