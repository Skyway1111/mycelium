#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <dlfcn.h>
#include <time.h>

typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong;
typedef void *cl_platform_id; typedef void *cl_device_id; typedef void *cl_context;
typedef void *cl_command_queue; typedef void *cl_program; typedef void *cl_kernel; typedef void *cl_mem;
#define CL_DEVICE_TYPE_GPU (1UL << 2)
#define CL_MEM_READ_WRITE (1UL << 0)
#define CL_PROGRAM_BUILD_LOG 0x1183

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }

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
    cl_int (*clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const void*, void*) = dlsym(lib, "clEnqueueNDRangeKernel");
    cl_int (*clFinish)(cl_command_queue) = dlsym(lib, "clFinish");

    cl_platform_id plat; cl_device_id dev; cl_int err;
    clGetPlatformIDs(1, &plat, NULL); clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err);

    const char *src =
        "__kernel void k_m16n8k128(uint iters, __global uint *out) {\n"
        "  uint a0 = get_global_id(0), a1 = a0 ^ 0x12345678U, b0 = a0 * 0x9E3779B9U;\n"
        "  uint c0=0, c1=0, c2=0, c3=0;\n"
        "  for (uint i = 0; i < iters; ++i) {\n"
        "    asm volatile(\"mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32.and.popc \"\n"
        "      \"{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\"\n"
        "      : \"+r\"(c0), \"+r\"(c1), \"+r\"(c2), \"+r\"(c3)\n"
        "      : \"r\"(a0), \"r\"(a1), \"r\"(b0));\n"
        "    a0 ^= c0;\n"
        "  }\n"
        "  out[get_global_id(0)] = c0 ^ c1 ^ c2 ^ c3;\n"
        "}\n"
        "__kernel void k_m16n8k256(uint iters, __global uint *out) {\n"
        "  uint a0 = get_global_id(0), a1 = a0 ^ 0x12345678U, a2 = a0 + 7, a3 = a1 + 9;\n"
        "  uint b0 = a0 * 0x9E3779B9U, b1 = b0 ^ 0x55555555U;\n"
        "  uint c0=0, c1=0, c2=0, c3=0;\n"
        "  for (uint i = 0; i < iters; ++i) {\n"
        "    asm volatile(\"mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc \"\n"
        "      \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
        "      : \"+r\"(c0), \"+r\"(c1), \"+r\"(c2), \"+r\"(c3)\n"
        "      : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n"
        "    a0 ^= c0;\n"
        "  }\n"
        "  out[get_global_id(0)] = c0 ^ c1 ^ c2 ^ c3;\n"
        "}\n";
    size_t len = strlen(src);
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, &len, &err);
    err = clBuildProgram(prog, 1, &dev, "-cl-nv-verbose", NULL, NULL);
    size_t lsz = 0; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &lsz);
    char *log = malloc(lsz + 1); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, lsz, log, NULL); log[lsz] = 0;
    printf("Build (%d):\n%s\n", err, log);
    if (err) return 1;

    size_t gsz = 1UL << 18, loc = 256;
    cl_mem d_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, gsz * 4, NULL, &err);
    uint32_t iters = 4096;
    const char *knames[2] = {"k_m16n8k128", "k_m16n8k256"};
    for (int i = 0; i < 2; ++i) {
        cl_kernel k = clCreateKernel(prog, knames[i], &err);
        clSetKernelArg(k, 0, 4, &iters);
        clSetKernelArg(k, 1, sizeof(cl_mem), &d_out);
        clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &loc, 0, NULL, NULL);
        clFinish(q);
        double t0 = now_s();
        for (int r = 0; r < 10; ++r) clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &loc, 0, NULL, NULL);
        clFinish(q);
        double dt = now_s() - t0;
        double warp_ops = 10.0 * (double)(gsz / 32) * (double)iters;
        double g_warp_ops_s = warp_ops / dt / 1e9;
        // At 84 SMs * 2.8 GHz = 235.2 G SM-cycles/s:
        double cyc_per_warp_op = 235.2 / g_warp_ops_s;
        printf("[%s] %.2f B warp-MMAs/s | ~%.2f SM-cycles/warp-MMA (at 2.8GHz) | %.1f TOPS-b1\n",
               knames[i], g_warp_ops_s, cyc_per_warp_op,
               g_warp_ops_s * (i == 0 ? 16.0*8*128*2 : 16.0*8*256*2) / 1e3);
    }
    return 0;
}
