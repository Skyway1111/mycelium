import csv
import gzip
from collections import Counter,defaultdict
from pathlib import Path
from terrain import save

def publish():
    build=Path('.build')
    scans=[];paths=sorted(build.glob('hits-*.tsv'),key=lambda f:int(f.stem.split('-')[1]))
    types={'all':0,'two_tight_large':1,'three_wide_large':2,'large_buried':4,'large_fossil_window':8,'west_contact':16,'fossil_first':32,'two_wide_close':64,'every_tight_west':128}
    groups=[*types,'single_large_buried','double_large_buried']
    peaks=defaultdict(Counter);counts=Counter();worlds=set();rankfields=('solid6','solid26','solidMixed','floor6','floor26','floorMixed')
    with gzip.open('results/scored_realizations.tsv.gz','wt',compresslevel=6) as archive:
        columns=('world','cx','cz','track',*rankfields);wr=csv.writer(archive,delimiter='\t',lineterminator='\n');wr.writerow(columns)
        end=0
        for h in paths:
            mode,start,n,warm,qualified,hits,sec,speed=h.with_suffix('.log').read_text().split()
            assert int(start)==end;end=int(start)+int(n)
            tracks=Counter()
            with h.open() as raw,h.with_name(h.name.replace('hits-','scores-')).open() as scored:
                rows=csv.DictReader(scored,delimiter='\t')
                for parts,r in zip(csv.reader(raw,delimiter='\t'),rows,strict=True):
                    assert parts==[r[k] for k in columns[:4]]
                    w=int(r['world']);index=((w%(1<<64))^0x6a09e667f3bcc909)>>4
                    assert int(start)<=index<end and w%16==6
                    worlds.add(w)
                    wr.writerow(r[k] for k in columns);mask=int(r['track'])
                    row={k:int(r[k]) for k in rankfields}
                    active=[name for name,bit in types.items() if not bit or mask&bit]
                    if mask&4:
                        if mask&1:active.append('double_large_buried')
                        elif not mask&(2|64):active.append('single_large_buried')
                    for group in active:
                        tracks[group]+=1
                        for field,x in row.items():
                            if x>peaks[group][field]:peaks[group][field]=x
                    tracks['two_or_more_windows']+=bool(mask&(1|2|64))
            assert tracks['all']==int(hits)
            counts.update(tracks)
            scans.append(dict(mode=mode,uStart=start,compatibleWorlds=n,firstSurvivors=warm,latticeQueries=qualified,
                              realizations=hits,twoTight=tracks['two_tight_large'],threeWide=tracks['three_wide_large'],
                              twoOrMoreWindows=tracks['two_or_more_windows'],seconds=sec,billionPerSecond=speed))
    save('results/scans.tsv',scans)
    groups=[dict(track=k,realizations=counts[k],**{f:peaks[k][f] for f in rankfields}) for k in groups]
    save('results/tracks.tsv',groups)
    sec=sum(float(s['seconds']) for s in scans)
    summary=[dict(compatibleWorlds=end,seconds=f'{sec:.6f}',billionPerSecond=f'{end/sec/1e9:.6f}',realizations=counts['all'],distinctWorlds=len(worlds),
                  twoTight=counts['two_tight_large'],threeWide=counts['three_wide_large'],twoOrMoreWindows=counts['two_or_more_windows'],
                  latticeQueries=sum(int(s['latticeQueries']) for s in scans))]
    save('results/totals.tsv',summary)
if __name__=='__main__':publish()
