import csv
import itertools
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
from bench import fixed, forward, launch

cases=[(5,7),(17,0),(0,17),(5,256),(42,-18),(-135789,51233),(-512,1024)]
tiles=['hiDiag6Reg16','hiXTile5','hiZTile5','axTile5','hiDiag6Reg16','hiFloorTile5','hiDiag6Reg16']
methods=['hiFreePartial60','hiXVec','hiZVec','axwideVec','hiFreePartial55','hiExactVec','hiFreeMidWarp']
n=1<<36

def sample():
    with open('logs/paired-telemetry.csv','w') as telemetry,open('logs/paired.csv','w',buffering=1) as fp:
        meter=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,clocks.current.sm,power.draw,temperature.gpu,utilization.gpu','--format=csv','-lms','200'],stdout=telemetry)
        try:
            w=csv.writer(fp);w.writerow('rep x z target schedule method kernel first candidates ms checked_Gs seeds'.split())
            for family in ['numeric','square']:
                for rep in range(12 if family=='numeric' else 6):
                    for ci,(x,z) in enumerate(cases):
                        if family=='numeric' and ci and rep>=6: continue
                        dec=forward(1000,x,z)
                        candidate='auto' if family=='numeric' else tiles[ci]
                        order=list(itertools.permutations(['native','wave1',candidate]))[(rep+ci)%6]
                        for method in order:
                            f=5 if method=='native' else fixed(x,z)
                            starts=[0,0x1234567800000000>>f,(1<<(64-f))-n,0x75f211c000000000>>f,0x920cb60000000000>>f,0xc30eb00000000000>>f]
                            start=starts[rep%6]
                            dt,hits=launch(method,dec,x,z,start,n)
                            if start==0: assert 1000 in hits,(x,z,method,hits)
                            for seed in hits: assert forward(seed,x,z)==dec
                            kernel=methods[ci] if method=='auto' else method
                            w.writerow([rep,x,z,dec,family,method,kernel,start,n,dt,n/dt/1e6,' '.join(map(str,hits))])
        finally:
            meter.terminate();meter.wait()

def summary():
    with open('logs/paired.csv') as inp,open('logs/summary.csv','w') as out:
        allrows=list(csv.DictReader(inp)); w=csv.writer(out)
        w.writerow('x z method kernel fixed_bits reps checked_Gs world_Ts full_days speed_vs_native speed_vs_paired_wave1 speed_vs_published_wave1 local_score minimum_Gs maximum_Gs'.split())
        for family in ('numeric','square'):
            for ci,(x,z) in enumerate(cases):
                subset=[r for r in allrows if int(r['x'])==x and int(r['z'])==z and r['schedule']==family]
                rates=lambda m:[float(r['checked_Gs']) for r in subset if r['method']==m]
                base=statistics.median(rates('native'))*32
                wave1=statistics.median(rates('wave1'))*(1<<fixed(x,z))
                for method in (['native','wave1','auto'] if family=='numeric' else [tiles[ci]]):
                    rate=rates(method);g=statistics.median(rate)
                    f=5 if method=='native' else fixed(x,z);e=g*(1<<f)
                    w.writerow([x,z,method,methods[ci] if method=='auto' else method,f,len(rate),g,e/1000,2**64/(e*1e9*86400),e/base,e/wave1,g/286.203439 if (x,z)==(5,7) else '',59-math.log2(e/base),min(rate),max(rate)])

def wall():
    d=forward(1000,5,7)
    cmds={'native':['build/native-cli','-s','0','-e',str(n*32-1)],'wave1':['build/wave1',d,5,7,0,n],'auto':['build/solver',d,5,7,0,n]}
    with open('logs/wall.csv','w') as fp:
        w=csv.writer(fp);w.writerow('round method prefixes wall_s recovered'.split())
        for r,order in enumerate(itertools.permutations(cmds)):
            for m in order:
                t=time.perf_counter(); result=subprocess.check_output(list(map(str,cmds[m])),text=True);sec=time.perf_counter()-t
                assert ('seed: 1000 ' if m=='native' else 'seed 1000\n') in result
                w.writerow([r,m,n,sec,1000])
if __name__=='__main__':
    import sys
    for op in sys.argv[1:] or ['sample','summary','wall']: globals()[op]()
