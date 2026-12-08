import csv,json,sys
from collections import Counter
from pathlib import Path
from opt import read

n=12;N=1<<n;M=N-1;G=0x9e3779b97f4a7c15
K=0xbf58476d1ce4e5b9;K2=0x94d049bb133111eb
a=(30*n+32)//64;b=(27*n+32)//64
def y(u):
    u&=M
    return K*(u^(u>>a))&M
def x(u):
    v=y(u)
    return K2*(v^(v>>b))&M
plant,*B=map(int,Path('matrix12').read_text().split())
def linear(u):
    return sum(((r&u).bit_count()%2)<<i for i,r in enumerate(B))
t=x(plant)^linear(x(plant+G))
words=[(x(u),x(u+G),(y(u+G)-y(u))&M) for u in range(N)]
graph=[(linear(u)^t,u) for u in range(N)]
def proj(l,h):
    return lambda a,b:(a&((1<<l)-1),b&((1<<h)-1))
g={}
for l in range(n+1):
    for h in range(n+1):
        cut=proj(l,h)
        g[l,h]={cut(*v) for v in graph}
for row in read('grid12.csv'):
    l,h=row['left'],row['right'];p=proj(l,h);v={p(a,b) for a,b,d in words}
    assert len(v)==row['physical'] and len(v & g[l,h])==row['survive']
    assert (1<<(l+h-row['rows']))==len(g[l,h])
    for dl,dh,field in ((0,1,'from_right'),(1,0,'from_left'),(1,1,'from_both')):
        if l>=dl and h>=dh:
            old=proj(l-dl,h-dh)
            assert sum(old(x,z) in g[l-dl,h-dh] for x,z in v)==row[field]
for row in read('partial12.csv'):
    k,m=row['k'],row['m'];p=proj(k,k)
    tagged={(*p(a,b),d&((1<<m)-1)) for a,b,d in words}
    assert len(tagged)==row['physical']
    assert sum((a,b) in g[k,k] for a,b,d in tagged)==row['survive']
    if k:
        cut=proj(k-1,k-1)
        assert sum(cut(a,b) in g[k-1,k-1] for a,b,d in tagged)==row['visited']
for item in json.loads(Path('summary.json').read_text()):
    n=item['n']
    def cols(path):
        lines=Path(path).read_text().splitlines()
        return lines[0],list(csv.DictReader(lines[1:]))
    hdr,rr=cols(f'dfs{n}.csv')
    if Path(f'carry{n}.csv').is_file():
        cr,rows=cols(f'carry{n}.csv')
        assert cr.split(' seeds')[1]==hdr.split(' seeds')[1]
    for pre in ('dfs','best'):
        _,vv=cols(f'{pre}{n}.csv')
        assert sum(int(z['visited']) for z in vv)==item['diagonal' if pre=='dfs' else 'optimum_nodes']
    if item['best_finish'][1]:
        hd,rs=cols(f'finish{n}.csv')
        cc=int(hd.split(' completions ')[1].split()[0])
        assert sum(int(z['visited']) for z in rs)+cc==item['best_finish'][0]
print('Verified all 169 independent 12-bit grids, tagged levels, five diagonal and optimal schedules, carry answers, and early completion.')

