"""Compare a fresh centered generation with each published winner."""
import csv
import sys
from pathlib import Path
from measure import measure

def load(file='winners'):
    with open('results/'+file+'.tsv') as f:return list(csv.DictReader(f,delimiter='\t'))

def prepare():
    cases=dict.fromkeys((r['world'],r['scanCX'],r['scanCZ']) for r in load()+load('face_winners'))
    with open('.build/replay.worlds','w') as f:
        for i,(w,x,z) in enumerate(cases): print(w,x,z,file=f)

def check():
    expected={}
    with open('results/winner_blocks.tsv') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            p=tuple(int(r[k]) for k in ('x','y','z'))
            expected.setdefault(r['category'],set()).add((p,r['biome'],r['feature'],int(r['writerCX']),int(r['writerCZ']),int(r['inLargestFaceSubset'])))
    from measure import names
    faces=[]
    rows,ev=measure(['.build/replay.blocks'],faces)
    for target in load():
        case=target['category'];match=False
        for r in rows:
            if any(str(r[k])!=target[k] for k in ('world','scanCX','scanCZ','size26','size6','anchor26','anchor6','features26','features6','distanceSquared')):continue
            actual={(p,b,names[f],x,z,int(s)) for p,(b,f,x,z),s in ev[tuple(r[k] for k in ('world','scanCX','scanCZ','rank'))]}
            if actual==expected[case]:match=True;break
        if not match:raise ValueError('regeneration disagrees for '+case)
        print(case,target['world'],target['size26'],target['size6'],'matched')
    from measure import face_points
    face_expected={}
    with open('results/face_winner_blocks.tsv') as stream:
        for r in csv.DictReader(stream,delimiter='\t'):
            p=tuple(int(r[k]) for k in ('x','y','z'))
            face_expected.setdefault(r['category'],set()).add((p,r['biome'],r['feature'],int(r['writerCX']),int(r['writerCZ'])))
    for target in load('face_winners'):
        keys=('world','scanCX','scanCZ','anchor','size','distance')
        matches=[f for f in faces if all(str(f[k])==target[k] for k in keys)]
        if not any({(p,b,names[i],x,z) for p,(b,i,x,z) in face_points(f,ev)}==face_expected[target['category']] for f in matches):
            raise ValueError('face regeneration disagrees for '+target['category'])
        print('face',target['category'],target['world'],target['size'],'matched')
if __name__=='__main__':
    {'prepare':prepare,'check':check}[sys.argv[1]]()
