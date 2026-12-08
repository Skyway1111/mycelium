"""Exercise exact minimum common supports at toy widths and certified support witnesses at 64."""
from design import *
for n in (12,16,64):
    if n==64:
        js=json.loads((ROOT/'geometry.json').read_text())['windows']
        masks={int(k):int(v['support_witness'][1],16) for k,v in js.items()}
    else:
        masks={int(k):int(h,16) for k,s,h in map(str.split,(ROOT/f'toy_support{n}.txt').read_text().splitlines())}
    def selected(n,k):
        q=short(make(n)[0],masks[k])
        assert len(q)>=k
        return {'union':q[:k]}
    serialize(n,f'union_design{n}.txt',selected,sorted(masks))
