"""Solve binary observations by enumerating attainable output XOR masks and signed differences."""
import argparse, json, random, subprocess,time
from pathlib import Path
from model import dense,pair,pivots,project
ROOT=Path(__file__).resolve().parent
CS=0x6A09E667F3BCC909

def affine_masks(n,rows,t):
    m=(1<<n)-1
    # Low coordinates in the elimination order are x_H, high coordinates are beta.
    basis={}
    for i,r in enumerate(rows):
        l,h=r&m,r>>n
        v=(l^h)|(l<<n);b=t>>i&1
        while v:
            bit=(v&-v).bit_length()-1
            if bit not in basis:
                basis[bit]=v,b
                break
            z,c=basis[bit];v^=z;b^=c
        else:
            if b:return
    equations={j-n:(v>>n,b) for j,(v,b) in basis.items() if j>=n}
    free=[j for j in range(n) if j not in equations]
    def complete(x,hom):
        for j,(v,b) in sorted(equations.items(),reverse=True):
            x|=(((v&x).bit_count()^(0 if hom else b))&1)<<j
        return x
    base=complete(0,False);ds=[complete(1<<j,True) for j in free]
    for i in range(1<<len(ds)):
        if i:base^=ds[(i&-i).bit_length()-1]
        yield base

def solve(spec):
    n=spec['n'];t=int(spec['target'],0);rows=list(map(lambda s:int(s,0),spec['rows']))
    if not spec.get('folded',False):
        m=(1<<n)-1;a=(31*n+32)//64
        def fold(z):return (z^(z<<a))&m
        rows=[fold(r&m)|(fold(r>>n)<<n) for r in rows]
    t0=time.monotonic();solutions=[];count=nodes=rs=0
    with subprocess.Popen([str(ROOT/'coupled'),'xor',str(n)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
        for beta in affine_masks(n,rows,t):
            proc.stdin.write(str(beta)+'\n');proc.stdin.flush()
            result=json.loads(proc.stdout.readline());assert result['beta']==beta
            for u in result['u']:
                x,h=pair(u,n)[-2:]
                if project(x|(h<<n),rows)==t:solutions.append(u)
            count+=1;nodes+=result['nodes'];rs+=result['R_count']
        proc.stdin.close();assert proc.wait()==0
    assert len(solutions)==len(set(solutions))
    return dict(n=n,masks=count,R_queries=rs,nodes=nodes,seconds=time.monotonic()-t0,u=sorted(solutions),
                s=[hex(u^(CS&((1<<n)-1))) for u in sorted(solutions)])

def demo():
    results=[]
    for n,u in ((24,5282034),(64,6276206748780084574)):
        m=(1<<n)-1;rows,_=dense(n,4);L=[r&m for r in rows]
        # Make both halves dense and different using a binary transvection.
        q=random.Random(4481+n).getrandbits(n)&~4
        H=[r^(q if r&4 else 0) for r in L]
        rows=[l|(h<<n) for l,h in zip(L,H)]
        assert len(pivots(L))==len(pivots(H))==n
        x,h=pair(u,n)[-2:];t=project(x|(h<<n),rows)
        a=(31*n+32)//64
        def unfold(z):
            j=a
            while j<n:z^=(z<<j)&m;j*=2
            return z
        original=[unfold(r&m)|(unfold(r>>n)<<n) for r in rows]
        assert project((x^(x>>a))|((h^(h>>a))<<n),original)==t
        spec=dict(n=n,folded=False,rows=list(map(hex,original)),target=hex(t))
        (ROOT/f'observation{n}.json').write_text(json.dumps(spec,indent=1)+'\n')
        ans=solve(spec);assert u in ans['u'];results.append(ans)
    print(json.dumps(results,indent=1))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('instance',nargs='?');a=p.parse_args()
    if a.instance: print(json.dumps(solve(json.loads(Path(a.instance).read_text())),indent=1))
    else:demo()
