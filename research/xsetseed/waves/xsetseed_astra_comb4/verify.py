"""Independent full-width support membership and raw-output sensitivity verification."""
from pathlib import Path
import json
import random
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path('../xsetseed_astra_track2').resolve()))
from conditioned import Conditional
from model import G,K1,K2


def main():
    diagram=json.loads(Path('diagram36.json').read_text())
    lim=(1<<64)-1
    bound=2*((1<<34)-1)
    def contains(d):
        if (d-(G-bound))&lim > 2*bound:
            return False
        j=diagram['root']
        while j>1:
            bit,l,r=diagram['nodes'][j]
            j=r if d>>bit&1 else l
        return bool(j)
    rng=random.Random(929183)
    points=[G-bound-1,G-bound,G+bound,G+bound+1]
    points.extend(G+rng.randint(-bound,bound) for _ in range(64))
    for _ in range(64):
        u=rng.getrandbits(64)
        h=(u+G)&lim
        points.append(((h^(h>>30))-(u^(u>>30)))&lim)
    for d in points:
        ok=Conditional(64,(K1*d)&lim).mass>0
        assert contains(d)==ok
        Conditional.transitions.cache_clear()
        Conditional.suffix.cache_clear()
    inst=json.loads(Path('instances.jsonl').read_text().splitlines()[-1])
    cols=inst['B_columns']
    g=json.loads(Path('graph.jsonl').read_text().splitlines()[-1])
    def middle(x):
        w=pow(K2,-1,1<<64)*x&lim
        return w^(w>>27)^(w>>54)
    def test(x):
        l=g['target']
        for j,c in enumerate(cols):
            if x>>j&1:l^=c
        d=pow(K1,-1,1<<64)*(middle(x)-middle(l))&lim
        return ((d>>30)&3,d&3) not in {(1,3),(2,1)}
    for j,x in enumerate(g['essential_witnesses']):
        assert test(x)!=test(x^(1<<j))
    splices=[json.loads(s) for s in Path('splices.jsonl').read_text().splitlines()]
    for r in splices:
        n=r['n']
        expected=[(1<<n)-1-(1<<i) for i in range(n)]
        assert r['edges']==expected and r['strict_edges']==expected
    print(json.dumps(dict(point_counts=len(points),present=sum(map(contains,points)),
                          essential_witnesses=len(g['essential_witnesses']),splices=len(splices))))


if __name__=='__main__':
    main()
