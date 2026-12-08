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
#define CL_MEM_READ_ONLY  (1UL << 2)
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
        "#define K_GOLDEN 0x9E3779B97F4A7C15UL\n"
        "inline uint shf_r(uint lo, uint hi, uint s){uint r; asm(\"shf.r.wrap.b32 %0,%1,%2,%3;\":\"=r\"(r):\"r\"(lo),\"r\"(hi),\"r\"(s)); return r;}\n"
        "inline uint shfl_idx(uint v, uint l){uint r; asm(\"shfl.sync.idx.b32 %0,%1,%2,31,0xffffffff;\":\"=r\"(r):\"r\"(v),\"r\"(l)); return r;}\n"
        "inline void mix_q1(uint s_lo, uint s_hi, uint *ol, uint *oh){\n"
        "  uint rl, rh; asm(\"{\\n\\t .reg .u32 t0,t1,a0,a1,y0,y1; .reg .u64 p;\\n\\t\"\n"
        "  \"shf.r.wrap.b32 t0,%2,%3,30; shr.u32 t1,%3,30; xor.b32 t0,t0,%2; xor.b32 t1,t1,%3;\\n\\t\"\n"
        "  \"mul.wide.u32 p,t0,0x1CE4E5B9; mov.b64 {a0,a1},p; mad.lo.u32 a1,t1,0x1CE4E5B9,a1; mad.lo.u32 a1,t0,0xBF58476D,a1;\\n\\t\"\n"
        "  \"shf.r.wrap.b32 y0,a0,a1,27; shr.u32 y1,a1,27; xor.b32 y0,y0,a0; xor.b32 y1,y1,a1;\\n\\t\"\n"
        "  \"mul.wide.u32 p,y0,0x133111EB; mov.b64 {%0,%1},p; mad.lo.u32 %1,y1,0x133111EB,%1; mad.lo.u32 %1,y0,0x94D049BB,%1;}\\n\\t\"\n"
        "  :\"=r\"(rl),\"=r\"(rh):\"r\"(s_lo),\"r\"(s_hi)); *ol=rl; *oh=rh;\n"
        "}\n"
        "inline void mix_q2(uint s_lo, uint s_hi, uint *o0l, uint *o0h, uint *o1l, uint *o1h){\n"
        "  uint r0l,r0h,r1l,r1h; asm(\"{\\n\\t .reg .u32 t0,t1,a0,a1_0,a1_1,base_y,y0l,y0h,y1l,y1h,d; .reg .u64 p; .reg .pred pr;\\n\\t\"\n"
        "  \"shf.r.wrap.b32 t0,%4,%5,30; shr.u32 t1,%5,30; xor.b32 t0,t0,%4; xor.b32 t1,t1,%5;\\n\\t\"\n"
        "  \"mul.wide.u32 p,t0,0x1CE4E5B9; mov.b64 {a0,a1_0},p; mad.lo.u32 a1_0,t1,0x1CE4E5B9,a1_0; mad.lo.u32 a1_0,t0,0xBF58476D,a1_0;\\n\\t\"\n"
        "  \"and.b32 d,t1,2; setp.ne.u32 pr,d,0; selp.u32 d,0xC636348E,0x39C9CB72,pr; add.u32 a1_1,a1_0,d; xor.b32 a1_1,a1_1,0x80000000;\\n\\t\"\n"
        "  \"shr.u32 base_y,a0,27; xor.b32 base_y,base_y,a0;\\n\\t\"\n"
        "  \"shl.b32 y0l,a1_0,5; xor.b32 y0l,y0l,base_y; shr.u32 y0h,a1_0,27; xor.b32 y0h,y0h,a1_0;\\n\\t\"\n"
        "  \"mul.wide.u32 p,y0l,0x133111EB; mov.b64 {%0,%1},p; mad.lo.u32 %1,y0h,0x133111EB,%1; mad.lo.u32 %1,y0l,0x94D049BB,%1;\\n\\t\"\n"
        "  \"shl.b32 y1l,a1_1,5; xor.b32 y1l,y1l,base_y; shr.u32 y1h,a1_1,27; xor.b32 y1h,y1h,a1_1;\\n\\t\"\n"
        "  \"mul.wide.u32 p,y1l,0x133111EB; mov.b64 {%2,%3},p; mad.lo.u32 %3,y1h,0x133111EB,%3; mad.lo.u32 %3,y1l,0x94D049BB,%3;}\\n\\t\"\n"
        "  :\"=r\"(r0l),\"=r\"(r0h),\"=r\"(r1l),\"=r\"(r1h):\"r\"(s_lo),\"r\"(s_hi)); *o0l=r0l;*o0h=r0h;*o1l=r1l;*o1h=r1h;\n"
        "}\n"
        "__kernel void a_q1_only(uint steps, __global uint *out){\n"
        "  ulong u = get_global_id(0)*K_GOLDEN; uint acc=0;\n"
        "  for(uint k=0;k<steps;++k){ u+=K_GOLDEN; uint l,h; mix_q1((uint)u,(uint)(u>>32),&l,&h); acc^=l^h; }\n"
        "  if(acc==0xDEADBEEFU) out[0]=acc;\n"
        "}\n"
        "__kernel void a_q2_only(uint steps, __global uint *out){\n"
        "  ulong u = get_global_id(0)*K_GOLDEN; uint acc=0;\n"
        "  for(uint k=0;k<steps;++k){ u+=K_GOLDEN; uint l0,h0,l1,h1; mix_q2((uint)u,(uint)(u>>32),&l0,&h0,&l1,&h1); acc^=l0^h0^l1^h1; }\n"
        "  if(acc==0xDEADBEEFU) out[0]=acc;\n"
        "}\n"
        "__kernel void a_q2_4lds(uint steps, __global ushort *g, __global uint *out){\n"
        "  __local ushort lut[49152]; uint lid=get_local_id(0), lsz=get_local_size(0);\n"
        "  for(uint i=lid;i<49152;i+=lsz) lut[i]=g[i]; barrier(CLK_LOCAL_MEM_FENCE);\n"
        "  const __local ushort *L0=lut,*L1=lut+16384,*L2=lut+32768,*L3=lut+40960;\n"
        "  ulong u = get_global_id(0)*K_GOLDEN; uint acc=0;\n"
        "  for(uint k=0;k<steps;++k){ u+=K_GOLDEN; uint l0,h0,l1,h1; mix_q2((uint)u,(uint)(u>>32),&l0,&h0,&l1,&h1);\n"
        "    acc ^= (uint)L0[l0&0x3FFFU] ^ (uint)L1[(l0>>14)&0x3FFFU] ^ (uint)L2[shf_r(l0,h0,28)&0x1FFFU] ^ (uint)L3[(h0>>9)&0x1FFFU];\n"
        "    acc ^= (uint)L0[l1&0x3FFFU] ^ (uint)L1[(l1>>14)&0x3FFFU] ^ (uint)L2[shf_r(l1,h1,28)&0x1FFFU] ^ (uint)L3[(h1>>9)&0x1FFFU]; }\n"
        "  if(acc==0xDEADBEEFU) out[0]=acc;\n"
        "}\n"
        "__kernel void a_q2_3lds(uint steps, __global ushort *g, __global uint *out){\n"
        "  __local ushort lut[49152]; uint lid=get_local_id(0), lsz=get_local_size(0);\n"
        "  for(uint i=lid;i<49152;i+=lsz) lut[i]=g[i]; barrier(CLK_LOCAL_MEM_FENCE);\n"
        "  const __local ushort *L0=lut,*L1=lut+16384,*L2=lut+32768;\n"
        "  ulong u = get_global_id(0)*K_GOLDEN; uint acc=0;\n"
        "  for(uint k=0;k<steps;++k){ u+=K_GOLDEN; uint l0,h0,l1,h1; mix_q2((uint)u,(uint)(u>>32),&l0,&h0,&l1,&h1);\n"
        "    acc ^= (uint)L0[l0&0x3FFFU] ^ (uint)L1[(l0>>14)&0x3FFFU] ^ (uint)L2[shf_r(l0,h0,28)&0x1FFFU];\n"
        "    acc ^= (uint)L0[l1&0x3FFFU] ^ (uint)L1[(l1>>14)&0x3FFFU] ^ (uint)L2[shf_r(l1,h1,28)&0x1FFFU]; }\n"
        "  if(acc==0xDEADBEEFU) out[0]=acc;\n"
        "}\n"
        "__kernel void a_q1_4lds2shfl(uint steps, __global ushort *g, __global uint *out){\n"
        "  __local ushort lut[49152]; uint lid=get_local_id(0), lsz=get_local_size(0);\n"
        "  for(uint i=lid;i<49152;i+=lsz) lut[i]=g[i]; barrier(CLK_LOCAL_MEM_FENCE);\n"
        "  const __local ushort *L0=lut,*L1=lut+16384,*L2=lut+32768,*L3=lut+40960;\n"
        "  uint S0=lid*17U, S1=lid*31U;\n"
        "  ulong u = get_global_id(0)*K_GOLDEN; uint acc=0;\n"
        "  for(uint k=0;k<steps;++k){ u+=K_GOLDEN; uint l0,h0; mix_q1((uint)u,(uint)(u>>32),&l0,&h0);\n"
        "    acc ^= (uint)L0[l0&0x3FFFU] ^ (uint)L1[(l0>>14)&0x3FFFU] ^ (uint)L2[shf_r(l0,h0,28)&0x1FFFU] ^ (uint)L3[(h0>>9)&0x1FFFU]\n"
        "         ^ shfl_idx(S0,(h0>>22)&31U) ^ shfl_idx(S1,h0>>27); }\n"
        "  if(acc==0xDEADBEEFU) out[0]=acc;\n"
        "}\n";

    size_t len = strlen(src);
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src, &len, &err);
    err = clBuildProgram(prog, 1, &dev, "-cl-nv-verbose", NULL, NULL);
    if (err) {
        size_t l=0; clGetProgramBuildInfo(prog,dev,CL_PROGRAM_BUILD_LOG,0,NULL,&l);
        char *b=malloc(l+1); clGetProgramBuildInfo(prog,dev,CL_PROGRAM_BUILD_LOG,l,b,NULL); b[l]=0;
        printf("ERR: %s\n", b); return 1;
    }
    cl_mem d_g = clCreateBuffer(ctx, CL_MEM_READ_ONLY, 49152*2, NULL, &err);
    cl_mem d_o = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 16, NULL, &err);
    size_t gsz = 1UL << 20;
    uint32_t steps = 2048;

    struct { const char *name; int mul; int has_g; size_t lsz; } ts[] = {
        {"a_q1_only",     1, 0, 256},
        {"a_q2_only",     2, 0, 256},
        {"a_q2_3lds",     2, 1, 512},
        {"a_q2_4lds",     2, 1, 512},
        {"a_q1_4lds2shfl",1, 1, 512},
    };
    for (int i = 0; i < 5; ++i) {
        cl_kernel k = clCreateKernel(prog, ts[i].name, &err);
        uint32_t st = ts[i].mul == 1 ? steps * 2 : steps;
        clSetKernelArg(k, 0, 4, &st);
        if (ts[i].has_g) { clSetKernelArg(k, 1, sizeof(cl_mem), &d_g); clSetKernelArg(k, 2, sizeof(cl_mem), &d_o); }
        else clSetKernelArg(k, 1, sizeof(cl_mem), &d_o);
        clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &ts[i].lsz, 0, NULL, NULL); clFinish(q);
        double t0 = now_s();
        for (int r = 0; r < 12; ++r) clEnqueueNDRangeKernel(q, k, 1, NULL, &gsz, &ts[i].lsz, 0, NULL, NULL);
        clFinish(q);
        double dt = now_s() - t0;
        double bps = (12.0 * (double)gsz * st * ts[i].mul) / dt / 1e9;
        double cyc = 7526.4 / bps; // at 2.8 GHz
        printf("[%-16s] %7.2f B seeds/s | ~%5.2f SM-cyc/32 seeds\n", ts[i].name, bps, cyc);
    }
    return 0;
}
