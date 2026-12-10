"""Compare full truth tables and independent native BDD decisions."""
from pathlib import Path
import json, random, subprocess, tempfile
from functools import lru_cache
from support import calculate, boundaries, step, DIAGONAL, mask

G = 0x9e3779b97f4a7c15
rng = random.Random(104729)


def native_test():
    n, a, r = 64, 30, 4
    graph = json.loads((Path('..')/'xsetseed_astra_comb4'/'diagram36.json').read_text())
    count, _ = calculate(n,a,G)
    assert count == graph['support'] == 40106721235
    cache = lru_cache(80)(lambda h: boundaries(a,r,G,h))
    def accept(d):
        h = d >> a
        rel = cache(h)[d & mask(r)]
        for j in range(r,a):
            rel = step(rel,G>>j&1,G>>(j+a)&1,h>>j&1,d>>j&1)
        return bool(rel & DIAGONAL)
    w, pos, neg = 2*mask(n-a), 0, 0
    for shift in (0, 11, 26, 43):
        origin = rng.getrandbits(n)
        for j in range(4096):
            u = origin ^ j << shift
            v = (u+G) & mask(n)
            d = ((v^(v>>a))-(u^(u>>a))) & mask(n)
            assert accept(d)
    for i in range(8192):
        d = (G + rng.randint(-w,w)) & mask(n)
        node = graph['root']
        while node>1:
            bit,l,h = graph['nodes'][node]
            node = (l,h)[d>>bit&1]
        assert accept(d) == bool(node)
        if node: pos += 1
        else: neg += 1
    return dict(n=n,full_count=count,seed_slices=[4096]*4,random_positive=pos,random_negative=neg)


if __name__ == '__main__':
    with open('support_checks.jsonl','w',buffering=1) as log, tempfile.TemporaryDirectory() as temp:
        for n in range(12,29):
            a=(30*n+32)//64
            B=mask(a)<<a
            for name, g in [('literal',G&mask(n)),('growing-odd',B+1),('random',rng.getrandbits(n)|1)]:
                path = Path(temp)/'oracle'
                subprocess.run(['./oracle',str(n),str(g),str(path)],check=True)
                count, table = calculate(n,a,g,True)
                assert table == path.read_bytes()
                if name=='growing-odd':
                    assert count >= 1 << (n-a-1)
                print(json.dumps(dict(n=n,a=a,stride=name,g=g,count=count)), file=log)
        print(json.dumps(native_test()),file=log)

    with open('native_extremal.jsonl','w',buffering=1) as log:
        for g in [mask(30)<<30,(mask(30)<<30)+1,1,5]:
            count,_=calculate(64,30,g)
            print(json.dumps(dict(g=g,n=64,support=count)),file=log)
