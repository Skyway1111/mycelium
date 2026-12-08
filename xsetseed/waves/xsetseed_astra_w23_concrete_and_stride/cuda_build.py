"""Build the indexed baseline and a fused four-bit stride variant in a private directory."""
from pathlib import Path
import tempfile
import subprocess
import os
HERE=Path(__file__).resolve().parent
GPU=HERE.parent.parent/'gpu'
BUILD=HERE/'tmp'
BUILD.mkdir(exist_ok=True)
def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
head,tail=(GPU/'stream_fast.cuh').read_text().split('// Tuned hoisted 4-strip')
tail=replace(tail,'bool stats=false>','bool stats=false,bool stride=false,bool physical=false>')
tail=replace(tail,'unsigned bp0=0,bp1=0;','unsigned bp0=0,bp1=0,raw0=0,raw1=0;')
tail=replace(tail,'fastPackBins<6,N,32>(liftCoord<6>(base.h^q1.h,q1.l),bp1);','''fastPackBins<6,N,32>(liftCoord<6>(base.h^q1.h,q1.l),bp1);
    if constexpr(stride){raw0=unsigned(mid(base.h^q0.h))&15u;raw1=unsigned(mid(base.h^q1.h))&15u;}''')
tail=replace(tail,'bs[2*j]=v0;bs[2*j+1]=v1;','''if constexpr(stride){
     unsigned cm=carryMap<6>(unsigned(mid(base.l^p.l)));
     v0&=__shfl_sync(~0u,cm,raw0);v1&=__shfl_sync(~0u,cm,raw1);
    }
    bs[2*j]=v0;bs[2*j+1]=v1;''')
tail=replace(tail,'  verify(v.h,v.l,out);','  if constexpr(physical)centerVerify<stats>(v,out);else verify(v.h,v.l,out);')
(BUILD/'combined.cuh').write_text('#include "gpu_center.cuh"\n'+head+'// Tuned hoisted 4-strip'+tail)
src=replace((GPU/'stream_fast.cu').read_text(),'#include "stream_fast.cuh"','#include "combined.cuh"')
src=src.replace("(s.type=='P'||s.type=='R')","(s.type=='P'||s.type=='R'||s.type=='Q'||s.type=='U'||s.type=='V'||s.type=='W'||s.type=='Y')")
src=replace(src,'int grid=sm*bp;','''int grid=sm*bp;
  if(s.type=='W')streamFastOptKernel<3,1,256,4,false,true,true><<<grid,block,block*8>>>(tab,delta,org,tiles,out);else
  if(s.type=='Y')streamFastOptKernel<3,1,256,4,true,true,true><<<grid,block,block*8>>>(tab,delta,org,tiles,out);else
  if(s.type=='Q')streamFastOptKernel<3,1,256,4,false,true><<<grid,block,block*8>>>(tab,delta,org,tiles,out);else
  if(s.type=='U')streamFastOptKernel<3,1,256,4,true,true><<<grid,block,block*8>>>(tab,delta,org,tiles,out);else
  if(s.type=='V')streamFastOptKernel<3,1,256,4,true,false><<<grid,block,block*8>>>(tab,delta,org,tiles,out);else''')
src=replace(src,'std::string(argv[1])=="--scan-carry"?"K6635":"P6635"','std::string(argv[1])=="--scan-center"?"W6635":std::string(argv[1])=="--scan-stride"?"Q6635":std::string(argv[1])=="--scan-carry"?"K6635":"P6635"')
src=replace(src,'std::string(argv[1])=="--scan"||','std::string(argv[1])=="--scan-center"||std::string(argv[1])=="--scan-stride"||std::string(argv[1])=="--scan"||')
src=replace(src,'setupCarry();setupWrapped();',"setupCarry();setupWrapped();if(s.type=='W'||s.type=='Y')setupCenter();")
src=replace(src,'void clear(){CK(cudaMemset',"""void clear(){if(s.type=='Y'){U zero=0;CK(cudaMemcpyToSymbol(dcPreComplete,&zero,sizeof(zero)));CK(cudaMemcpyToSymbol(dcEquality,&zero,sizeof(zero)));}CK(cudaMemset""")
src=replace(src,'if(check){std::vector<U> ref;',r'''if(s.type=='Y'){U n=0,e=0;CK(cudaMemcpyFromSymbol(&n,dcPreComplete,sizeof(n)));CK(cudaMemcpyFromSymbol(&e,dcEquality,sizeof(e)));printf("{\"center_completions\":%llu,\"final_equalities\":%llu}\n",n,e);}
 if(check){std::vector<U> ref;''')
wave=replace((GPU/'wave.cuh').read_text(),'in("carry11.bin",std::ios::binary)',
             'in(std::filesystem::canonical("/proc/self/exe").parent_path()/"carry11.bin",std::ios::binary)')
(BUILD/'wave_local.cuh').write_text(wave)
src='#include <filesystem>\n'+replace(src,'#include "wave.cuh"','#include "wave_local.cuh"')
(BUILD/'native_gpu.cu').write_text(src)
table=BUILD/'carry11.bin'
if not table.exists():table.symlink_to(GPU/'carry11.bin')
env={**os.environ,'TMPDIR':str(BUILD),'CUDA_CACHE_DISABLE':'1'}
with (BUILD/'build.log').open('w') as f:
    subprocess.run(['/usr/local/cuda/bin/nvcc','-O3','-std=c++20','-arch=sm_120','-allow-unsupported-compiler',
                    '-I'+str(GPU),'-I'+str(HERE),'-Xcompiler=-march=native,-fopenmp','-Xptxas=-v','native_gpu.cu','-o','native_gpu'],
                   cwd=BUILD,env=env,stderr=f,check=True)
