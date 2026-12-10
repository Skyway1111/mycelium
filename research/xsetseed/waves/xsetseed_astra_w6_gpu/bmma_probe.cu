#include <cuda_runtime.h>
__global__ void probe(unsigned* result,unsigned a,unsigned b){
 unsigned x,y,z,w;
 asm volatile("mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32.and.popc {%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};":"=r"(x),"=r"(y),"=r"(z),"=r"(w):"r"(a),"r"(a),"r"(b),"r"(0)); result[threadIdx.x]=x+y+z+w;
}
