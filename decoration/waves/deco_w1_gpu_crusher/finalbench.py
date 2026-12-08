import csv
import os
import subprocess
import time
from measure import DEC, record
from verify import forward, fixed

def main():
    n=1<<36
    jobs=[]
    for r in range(12):
        start=[0,0x12345678800000,0x7ffffe000000000][r%3]
        methods=['ref86','ref120','auto']
        # Counterbalance position and which program immediately precedes the others.
        methods=methods[r//2%3:]+methods[:r//2%3]
        if r%2: methods.reverse()
        for m in methods: jobs.append((r,m,512 if m.startswith('ref') else 0,DEC,5,7,start,n))
    with open('logs/telemetry.csv','w') as tele:
        meter=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,clocks.current.sm,power.draw,temperature.gpu,utilization.gpu','--format=csv','-lms','200'],stdout=tele)
        try: record('paired',jobs)
        finally:
            meter.terminate(); meter.wait()
    with open('logs/wall.csv','w') as stream:
        w=csv.writer(stream); w.writerow(['rep','method','prefixes','wall_s','seed'])
        for r in range(6):
            for m in (['ref120','auto'] if r%2==0 else ['auto','ref120']):
                cmd=['build/ref120','-s','0','-e',str(n*32-1)] if m=='ref120' else ['build/solver',str(DEC),'5','7','0',str(n)]
                t=time.perf_counter(); data=subprocess.check_output(cmd,text=True); dt=time.perf_counter()-t
                assert ('seed: 1000 ' if m=='ref120' else 'seed 1000\n') in data
                w.writerow([r,m,n,dt,1000])
    cases=[(5,7),(-135789,51233),(42,-18),(5,256),(4096,1),(17,0),(0,17),(-512,1024)]
    jobs=[]
    for r in range(3):
        for x,z in cases:
            dec=forward(1000,x,z)
            for method in (['ref120','auto'] if r%2==0 else ['auto','ref120']):
                f=fixed(x,z)
                # Use independent 2^35-prefix samples for very high valuations.
                size=1<<(35+(f-5 if method=='ref120' and f<=8 else 0))
                jobs.append((r,method,512 if method=='ref120' else 0,dec,x,z,0,size))
    record('coordinate-final',jobs)
if __name__=='__main__': main()
