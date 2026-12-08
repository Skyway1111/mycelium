#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <dlfcn.h>

typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong;
typedef void *cl_platform_id; typedef void *cl_device_id; typedef void *cl_context;
typedef void *cl_command_queue; typedef void *cl_program; typedef void *cl_kernel;

#define CL_DEVICE_TYPE_GPU (1UL << 2)
#define CL_DEVICE_MAX_COMPUTE_UNITS 0x1002
#define CL_DEVICE_LOCAL_MEM_SIZE 0x1023
#define CL_DEVICE_MAX_WORK_GROUP_SIZE 0x1004
#define CL_DEVICE_MAX_CLOCK_FREQUENCY 0x100C
#define CL_PROGRAM_BUILD_LOG 0x1183

int main(void) {
    void *lib = dlopen("libOpenCL.so.1", RTLD_LAZY);
    cl_int (*clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = dlsym(lib, "clGetPlatformIDs");
    cl_int (*clGetDeviceIDs)(cl_platform_id, cl_ulong, cl_uint, cl_device_id*, cl_uint*) = dlsym(lib, "clGetDeviceIDs");
    cl_int (*clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*) = dlsym(lib, "clGetDeviceInfo");
    cl_context (*clCreateContext)(const void*, cl_uint, const cl_device_id*, void*, void*, cl_int*) = dlsym(lib, "clCreateContext");
    cl_program (*clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = dlsym(lib, "clCreateProgramWithSource");
    cl_int (*clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*) = dlsym(lib, "clBuildProgram");
    cl_int (*clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*) = dlsym(lib, "clGetProgramBuildInfo");

    cl_platform_id plat; cl_device_id dev; cl_int err;
    clGetPlatformIDs(1, &plat, NULL); clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    cl_uint cu=0, clk=0; cl_ulong lmem=0; size_t wgs=0;
    clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(clk), &clk, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(wgs), &wgs, NULL);
    printf("CU=%u, max_clk=%u MHz, local_mem=%llu B, max_wg=%zu\n", cu, clk, (unsigned long long)lmem, wgs);

    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);

    // 1) Check -cl-nv-verbose on kernels_v3.cl
    FILE *fk = fopen("kernels_v3.cl", "rb"); fseek(fk, 0, SEEK_END); size_t klen = ftell(fk); fseek(fk, 0, SEEK_SET);
    char *ksrc = malloc(klen + 1); fread(ksrc, 1, klen, fk); ksrc[klen] = 0; fclose(fk);
    const char *srcs[1] = { ksrc };
    cl_program prog = clCreateProgramWithSource(ctx, 1, srcs, &klen, &err);
    err = clBuildProgram(prog, 1, &dev, "-cl-nv-verbose", NULL, NULL);
    size_t lsz = 0; clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &lsz);
    char *log = malloc(lsz + 1); clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, lsz, log, NULL); log[lsz] = 0;
    printf("=== kernels_v3 build (%d) ===\n%s\n", err, log);

    // 2) Probe BMMA b1 and.popc + 96KiB SMEM
    const char *bmma_src =
        "__kernel void k_bmma(__global uint *out) {\n"
        "  uint a0 = get_local_id(0), a1 = a0 + 1, b0 = a0 * 3;\n"
        "  uint c0=0, c1=0, c2=0, c3=0;\n"
        "  asm(\"mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc \"\n"
        "      \"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\"\n"
        "      : \"+r\"(c0), \"+r\"(c1), \"+r\"(c2), \"+r\"(c3)\n"
        "      : \"r\"(a0), \"r\"(a1), \"r\"(a0), \"r\"(a1), \"r\"(b0), \"r\"(b0));\n"
        "  out[get_global_id(0)] = c0 ^ c1 ^ c2 ^ c3;\n"
        "}\n"
        "__kernel void k_smem96(__global ushort *in, __global uint *out) {\n"
        "  __local ushort s[49152];\n"
        "  uint id = get_local_id(0);\n"
        "  s[id] = in[id]; barrier(CLK_LOCAL_MEM_FENCE);\n"
        "  out[get_global_id(0)] = s[id ^ 7];\n"
        "}\n";
    size_t blen = strlen(bmma_src);
    cl_program pb = clCreateProgramWithSource(ctx, 1, &bmma_src, &blen, &err);
    err = clBuildProgram(pb, 1, &dev, "-cl-nv-verbose", NULL, NULL);
    clGetProgramBuildInfo(pb, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &lsz);
    char *blog = malloc(lsz + 1); clGetProgramBuildInfo(pb, dev, CL_PROGRAM_BUILD_LOG, lsz, blog, NULL); blog[lsz] = 0;
    printf("=== bmma + smem96 probe (%d) ===\n%s\n", err, blog);
    return 0;
}
