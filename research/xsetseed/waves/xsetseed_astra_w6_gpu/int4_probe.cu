#include <cuda_runtime.h>
__global__ void probe(unsigned* result,unsigned a,unsigned b){
 unsigned x,y,z,w;
 asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 {%0,%1,%2,%3},{%4,%4,%4,%4},{%5,%5},{%6,%6,%6,%6};":"=r"(x),"=r"(y),"=r"(z),"=r"(w):"r"(a),"r"(b),"r"(0)); result[threadIdx.x]=x+y+z+w;
}
