import collections,csv,gzip,re
from pathlib import Path

def values(path):
    s=path.read_text()
    return dict(re.findall(r'(\w+)=([^\s]+)',s))

def save(name,rows):
    with (Path('results')/name).open('w') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)

def main():
    res=Path('results');rows=[]
    specs=[('corner[0-9].log','corner'),('corner-smoke.log','corner'),('pilot.log','pilot'),('depth[0-9][0-9].log','depth'),
           ('direct[0-9][0-9].log','direct'),('pairs-smoke.log','twoLargePilot'),('near[0-9]*.log','nearDirect'),
           ('near-smoke.log','nearDirectPilot'),('near-origin-smoke.log','nearOriginPilot'),('r64.log','nearLattice'),
           ('r256.log','nearLattice'),('r128-*.log','nearLattice'),('near-elite.log','originReplay')]
    for pat,track in specs:
        for f in sorted(res.glob(pat)):
            v=values(f)
            if v:rows.append(dict(track=track,shard=f.stem,**v))
    save('search.tsv',rows)
    with (res/'search.log.gz').open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as packed:
        for r in rows:
            f=res/(r['shard']+'.log')
            packed.write(f"{f.name} ".encode()+f.read_bytes().strip()+b'\n')
    ledger=collections.defaultdict(collections.Counter)
    for r in rows:
        dst=ledger[r['track']]
        for k in 'seeds candidates worlds boxes actual realizations primary near128 near256 nearHits hot hotRealizations twoLargeWorlds fossilOnlyWorlds originRealizations retained'.split():
            if k in r:dst[k]+=int(r[k])
        if 'worlds' in r and 'targets' in r:dst['pairs']+=int(r['worlds'])*int(r['targets'])
        if 'seconds' in r:dst['seconds']+=float(r['seconds'])
    summary=[dict(track=k,**{m:round(n,3) for m,n in vals.items()}) for k,vals in ledger.items()]
    save('search_totals.tsv',summary)
    for r in summary:print(r)
if __name__=='__main__':main()
