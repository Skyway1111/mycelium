import csv, json, math, pathlib
from collections import defaultdict

def read(name):
    return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(open(name))]

def calc(n):
    grid={(r['left'],r['right']):r for r in read(f'grid{n}.csv')}
    cost={(0,0):1}; path={(0,0):''}
    best=(2**n+1,'',0,0,2**n)
    for s in range(1,2*n+1):
        for i in range(max(0,s-n),min(s,n)+1):
            j=s-i;a=grid[i,j];cand=[]
            for di,dj,metric,step in ((1,0,'from_left','L'),(0,1,'from_right','H'),(1,1,'from_both','D')):
                if i>=di and j>=dj:
                    prior=i-di,j-dj
                    cand.append((cost[prior]+a[metric],path[prior]+step))
            cost[i,j],path[i,j]=min(cand)
            completions=a['survive']*2**(n-s+a['rows'])
            best=min(best,(cost[i,j]+completions,path[i,j],i,j,completions))
    phys=min((grid[i,n-i]['physical'],i,n-i) for i in range(n+1))
    diag=[grid[k,k] for k in range(n+1)]
    ref=[r for r in open(f'dfs{n}.csv') if not r.startswith('#')] if pathlib.Path(f'dfs{n}.csv').is_file() else None
    if ref:
        for g,r in zip(diag,csv.DictReader(ref),strict=True):
            assert g['survive']==int(r['survive']) and g['from_both']==int(r['visited'])
    part=read(f'partial{n}.csv')
    groups=defaultdict(list)
    for r in part:
        groups[r['m']].append(r)
        if not r['m']:
            k=r['k'];assert all((r['physical']==diag[k]['physical'],r['visited']==diag[k]['from_both'],r['survive']==diag[k]['survive']))
    return dict(n=n,half=diag[n//2],next=diag[n//2+1],min_cut=phys,
                diagonal=sum(r['from_both'] for r in diag), optimum_nodes=cost[n,n],
                optimum_path=path[n,n],best_finish=best,solutions=diag[-1]['survive'],
                partial={m:[rs[0]['classes'],rs[n//2]['visited'],rs[n//2]['survive'],sum(r['visited'] for r in rs)] for m,rs in groups.items()})

if __name__=='__main__':
    data=[calc(n) for n in (12,16,20,24,28)]
    pathlib.Path('summary.json').write_text(json.dumps(data,indent=2)+'\n')
    for row in data:
        print(row['n'],row['half']['physical'],row['min_cut'],row['diagonal'],row['optimum_nodes'],row['optimum_path'],row['best_finish'])

