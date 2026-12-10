import collections
import csv
import statistics
import subprocess
from pathlib import Path
import measure

main=-6891848762888992262
secondary=1403213307165593138
placement=[]
points=[]
for d in [main,secondary]:
    blocks={};origins=[]
    trace=subprocess.check_output(['.build/score','explain'],input=str(d)+'\n',text=True)
    for line in trace.splitlines():
        v=line.split()
        if v[0]=='origin':origins.append(tuple(map(int,v[1:])))
        if v[0]=='block':
            f,attempt,x,y,z,xx,yy,zz=map(int,v[1:])
            blocks[xx,yy,zz]=(f,attempt,x,y,z)
    c=max(measure.components(blocks,measure.directions),key=len)
    faces=sorted(measure.components(c,measure.face),key=lambda s:(-len(s),min(s)))
    bypoint={p:(i+1) for i,s in enumerate(faces) for p in s}
    tally=collections.Counter(blocks[p] for p in c)
    for f,attempt,x,y,z in origins:
        k=(f,attempt,x,y,z);n=tally[k]
        placement.append(dict(decoration=d,feature=measure.names[f],attempt=attempt,x=x,y=y,z=z,totalWritten=sum(v==k for v in blocks.values()),blocksIn26=n,blocksInLargest6=sum(blocks[p]==(f,attempt,x,y,z) for p in faces[0])))
    for p in sorted(blocks):
        f,attempt,*_=blocks[p]
        points.append(dict(decoration=d,x=p[0],y=p[1],z=p[2],feature=measure.names[f],attempt=attempt,inLargest26=int(p in bypoint),faceComponent=bypoint.get(p,0)))
for name,rows in [('reference_placements',placement),('reference_blocks',points)]:
    measure.save('results/'+name+'.tsv',rows,rows[0].keys())
summary=[]
for name,file in [('archive_first_10000','.build/archive-sample.tsv'),('unfiltered_control','.build/smoke-scores.tsv')]:
    rows=list(csv.DictReader(open(file),delimiter='\t'))
    summary.append(dict(sample=name,worlds=len(rows),mean26=statistics.mean(int(r['pure26']) for r in rows),max26=max(int(r['pure26']) for r in rows),mean6=statistics.mean(int(r['pure6']) for r in rows),max6=max(int(r['pure6']) for r in rows)))
measure.save('results/controls.tsv',summary,summary[0].keys())
