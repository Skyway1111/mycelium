"""Run the native checks, AB/BA timings and integer censuses in this directory."""
import argparse
import csv
import os
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
os.chdir(HERE)
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ['CUDA_CACHE_PATH']=str(HERE/'build/cuda-cache')
BASE='P6635'
METHODS=('R6 R6b16 C6mixed C6small C6half C6cold R7 R7b16 R7n4 R7lift1 S7 S7pad S7g2 S7flat S7n4 S7soa S7c2 S7c3 S7split S7cold S7b64 S7b64c2 S7b64c3 S7mix S7mixc2 S7mixsep S7padsep M7 M7split M8 M8split B7d256 B7d512 B8d256 B8d512 T7d256 T7d512 T8d256 T8d512 J7e3 J7e4 J8e3 J8e4').split()
COUNTERS=[f'T{k}d{d}c' for k in (7,8) for d in (256,512)]
GPUHEADER='method,bits,seed,geometry,cpu_checked,rep,generic,registers,local_bytes,method_index,hits,ms,trillion_per_s,filter_passes'
def gpu(f,methods,bits,seed,geometry,verify,reps):
    subprocess.run(['build/gpu',','.join(methods),str(bits),str(seed),geometry,str(int(verify)),str(reps)],stdout=f,check=True)
def output(name,header):
    f=open(name,'w',buffering=1);f.write(header+'\n');return f
def main():
    parser=argparse.ArgumentParser();parser.add_argument('task',choices=['verify','bench','final','counts','torus','sections','audit']);task=parser.parse_args().task
    if task=='verify':
        with output('gpu-verified.csv',GPUHEADER) as f:
            for seed in (123,240241):
                for geometry in ['regular','singular','same','left','empty','multi']:
                    gpu(f,[BASE,*METHODS,*COUNTERS],24,seed,geometry,True,1)
            for geometry in ['regular','singular','empty','multi']:
                gpu(f,[BASE,'S7mixsep','S7pad','M8split','T7d256','T8d512'],29,917,geometry,True,1)
    if task=='bench':
        with output('gpu-paired38.csv',GPUHEADER) as f:
            for method in METHODS:gpu(f,[BASE,method],38,123,'regular',False,4)
    if task=='final':
        with output('gpu-paired40.csv',GPUHEADER) as f:
            for seed in [123,917,240241]:
                for method in ['S7mixsep','S7pad']:
                    gpu(f,[BASE,method],40,seed,'regular',False,8)
    if task=='sections':
        with output('gpu-filter-sections.csv',GPUHEADER) as f:
            for seed in [123,917,240241]:
                gpu(f,[BASE,*COUNTERS],32,seed,'regular',False,1)
    if task=='audit':
        import re
        for name,dest in [('feature_audit','features-verified.csv'),('digest_audit','digest-verified.csv'),
                          ('law_audit','law-verified.csv'),('instruction_probe','instruction-verified.csv')]:
            with open(dest,'w') as f:subprocess.run(['build/'+name],stdout=f,check=True)
        sass=subprocess.check_output(['/usr/local/cuda/bin/cuobjdump','--dump-sass','build/instruction_probe'],text=True)
        with output('instructions.csv','mode,native_bmma,native_imma_u8,native_popc,lop3') as f:
            for fun in sass.split('Function : ')[1:]:
                mode=re.search(r'probeILi(\d)',fun).group(1)
                print(mode,fun.count('BMMA.'),fun.count('IMMA.16832.U8.U8'),len(re.findall(r'\bPOPC\b',fun)),fun.count('LOP3.'),sep=',',file=f)
        with output('gpu-stress.csv','method,seed,dense,cpu_hits,gpu_hits') as f:
            for m in [BASE,*METHODS,*COUNTERS]:
                for seed in (512,31203):subprocess.run(['build/gpu','--stress',m,str(seed)],stdout=f,check=True)
        subprocess.run(['python','file_audit.py'],check=True)
    if task=='counts':
        with output('palettes.csv','envelope,k,first,past,palette,can_reject,denominator,pass,pass_stride') as f:
            for style in ['signed','symmetric']:
                for k in range(7,11):
                    env={**os.environ};env.pop('W24_SYMMETRIC',None)
                    if style=='symmetric':env['W24_SYMMETRIC']='1'
                    rows=subprocess.check_output(['build/palette',str(k)],text=True,env=env).splitlines()
                    for row in rows:f.write(style+','+row+'\n')
        with output('features.csv','k,lift,D,tuned,b0,b1,b2,span0,span1,span2,denominator,pass') as f:
            for k in range(7,11):
                for e in range(1,5):subprocess.run(['build/features',str(k),str(e)],stdout=f,check=True)
        with output('spatial.csv','k,prefix_bits,centers,profiles,denominator,pass,pass_stride,mass,post_mass,post_stride_mass') as f:
            for k in range(5,11):subprocess.run(['build/spatial',str(k)],stdout=f,check=True)
    if task=='torus':
        with output('torus.csv','k,lift,bins,slabs,denominator_unmasked,pass_unmasked,denominator_masked,pass_3d_masked,pass_2d_masked') as f:
            for k in range(7,11):
                cfg=[(2,32,1),(2,32,4),(3,32,4),(3,64,4),(4,64,4)]
                if k>7:cfg.append((k-3,64,4))
                for e,b,slabs in cfg:
                    cmd=['build/torus',str(k),str(e),str(b),str(slabs)]
                    if k in (7,8) and e in (3,4) and b==64:cmd.append(f'build/lookup-{k}-{e}.bin')
                    subprocess.run(cmd,stdout=f,check=True)
if __name__=='__main__':main()
