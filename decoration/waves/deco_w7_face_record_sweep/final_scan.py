import csv
import subprocess
from pathlib import Path
from continue_sweep import stats

def last():
    return max(stats(),key=lambda r:int(r[1]))
def run():
    with open('.build/check-allwest.tsv','w') as out,open('logs/bench-allwest.tsv','w') as log:
        subprocess.run(['.build/sweep','0',str(1<<35),'allwest'],stdout=out,stderr=log,check=True)
    def load(name):
        return {tuple(map(int,r[:3])):int(r[3]) for r in csv.reader(open('.build/check-'+name+'.tsv'),delimiter='\t')}
    new=load('allwest');old=load('post')
    assert {k:v&127 for k,v in new.items() if v&127}==old
    bench=float(open('logs/bench-allwest.tsv').read().split()[-1])
    with open('logs/contact-audit.tsv','w') as log:
        print('worlds','allWest','withSupportOrDirect','identicalPriorRows',sep='\t',file=log)
        print(1<<35,len(new),len(old),len(old),sep='\t',file=log)
    while True:
        runs=stats();remaining=885-sum(float(r[-2]) for r in runs)
        if remaining<1:break
        prev=last();start=int(prev[1])+int(prev[2])
        rate=float(prev[-1]) if prev[0]=='allwest' else bench
        count=min(1<<40,int(remaining*rate*0.98e9)//(1<<28)*(1<<28))
        if count<(1<<28):break
        subprocess.run(['./run_shard.sh',str(start),str(count),'allwest'],check=True)
    Path('.build/scan.done').touch()
if __name__=='__main__':run()
