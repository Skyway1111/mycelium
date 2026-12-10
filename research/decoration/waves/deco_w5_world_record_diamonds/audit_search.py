from pathlib import Path
from ledger import values

build=Path('.build')
def logs(name):return values(Path('results')/(name+'.log'))
def lines(path):
    with path.open('rb') as f:return sum(1 for _ in f)

def main():
    realized=primary=exported=pairs=0
    for i in range(64):
        name=f'depth{i:02}';r=logs(name)
        n=int(r['worlds']);k=int(r['targets'])
        assert n==64424509440 and int(r['start'])==893000000536870912+i*n
        assert k==(25 if i<20 else 42),(name,k)
        seen=set();near128=near256=0
        with (build/(name+'.hot')).open() as f:
            for row in f:
                region=tuple(map(int,row.split()[:4]));assert region not in seen,(name,region)
                seen.add(region)
                radius=max(abs(region[2]),abs(region[3]))
                near128+=radius<=128;near256+=radius<=256
        assert len(seen)==int(r['hot']) and lines(build/(name+'.tsv'))==1+len(seen)
        assert near128==int(r['near128'])
        if 'near256' in r:assert near256==int(r['near256'])
        primary+=int(r['primary']);realized+=int(r['realizations']);exported+=len(seen);pairs+=n*k
    assert primary>=50000000
    for i in range(19):
        name=f'direct{i:02}';r=logs(name)
        near=int(r.get('nearHits',r.get('near128',r.get('near256',0))))
        n=int(r['hotRealizations'])+near
        assert lines(build/(name+('.hot' if i==0 else '.in')))==n
        assert lines(build/(name+'.tsv'))==n+1
    for i in range(16):
        name=f'near{i}';assert lines(build/(name+'.in'))==int(logs(name)['hot'])
        assert (build/(name+'.tsv')).stat().st_size>0
    for name in ['corner-smoke']+[f'corner{i}' for i in range(6)]:
        assert (build/(name+'.bin')).stat().st_size==8*int(logs(name)['candidates'])
    print(f'64 contiguous depth shards, {pairs} pairs, {realized} exact realizations, {primary} primary, {exported} unique exports.')
    print('Host counts matched all 19 directed shards, 16 near shards and seven corner buffers.')
if __name__=='__main__':main()
