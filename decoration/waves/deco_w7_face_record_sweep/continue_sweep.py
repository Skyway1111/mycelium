import csv
import os
import subprocess
import time
from pathlib import Path

build=Path('.build')
def stats():
    return [f.read_text().split() for f in build.glob('hits-*.log') if f.with_suffix('.tsv').exists()]

def run():
    while not (build/f'hits-{23<<40}.tsv').exists():time.sleep(1)
    modes=['contact','post','cache','pair','fossil']
    with open('logs/bench-final.tsv','w') as log:
        for mode in modes:
            with open(build/f'check-{mode}.tsv','w') as out:
                subprocess.run(['.build/sweep','0',str(1<<35),mode],stdout=out,stderr=log,check=True)
    def hits(name):
        with open(build/name) as f:return {tuple(map(int,r[:3])):int(r[3]) for r in csv.reader(f,delimiter='\t')}
    west=hits('speed-west.tsv');full=hits('speed-linear.tsv');contact=hits('check-contact.tsv')
    post=hits('check-post.tsv');cache=hits('check-cache.tsv');pairs=hits('check-pair.tsv')
    assert post==cache and all(contact[k]==v for k,v in post.items())
    assert all(contact[k]&15==v for k,v in west.items())
    assert {k:v&3 for k,v in full.items() if v&3}=={k:v&3 for k,v in pairs.items() if v&3}
    with open('logs/variant-audit.tsv','w') as f:
        print('interval','linear','west','contact','post','cache','pairs','matchedDoubleTriple',sep='\t',file=f)
        print(1<<35,len(full),len(west),len(contact),len(post),len(cache),len(pairs),sum(bool(v&3) for v in full.values()),sep='\t',file=f)
    timing={r[0]:float(r[-1]) for r in csv.reader(open('logs/bench-final.tsv'),delimiter='\t')}
    fastest=max(('post','cache','contact'),key=timing.get)
    start=24<<40
    def shard(mode,count):
        nonlocal start
        subprocess.run(['./run_shard.sh',str(start),str(count),mode],check=True)
        start+=count
    for mode in ('fossil','pair','fossil','pair'):shard(mode,1<<39)
    # Allocate the remaining measured GPU budget to contact-conditioned western large veins.
    while True:
        runs=stats();remaining=885-sum(float(r[-2]) for r in runs)
        if remaining<1:break
        speed=next((float(r[-1]) for r in sorted(runs,key=lambda r:int(r[1]),reverse=True) if r[0]==fastest),timing[fastest])
        n=min(1<<40,int(remaining*speed*0.98e9)//(1<<28)*(1<<28))
        if n<(1<<28):break
        shard(fastest,n)
    (build/'scan.done').touch()

if __name__=='__main__':run()
