"""Exact feasibility of A_a(u+G)=A_a(u)+D, with carry continuity between limbs."""
from itertools import product
def possible(n,a,G,D):
    lanes=(n+a-1)//a
    for middle in product(range(4),repeat=lanes-1):
        # Each boundary holds the incoming carry of both modular additions.
        init=(0,*middle);states={init}
        for j in range(a):
            width=sum(i*a+j<n for i in range(lanes));nxt=set()
            for s in states:
                c=[x&1 for x in s[:width]];d=[x>>1 for x in s[:width]]
                gb=[G>>(i*a+j)&1 for i in range(width)]
                db=[D>>(i*a+j)&1 for i in range(width)]
                right=[x^y for x,y in zip(c,gb)]+[0]
                if any(db[i]^d[i]^right[i]^right[i+1] for i in range(width)):continue
                for bits in product((0,1),repeat=width):
                    raw=bits+(0,)
                    out=tuple(((raw[i]+gb[i]+c[i])>>1)|(((raw[i]^raw[i+1])+db[i]+d[i])>>1)<<1 for i in range(width))
                    nxt.add(out+s[width:])
            states=nxt
        if any(s[:-1]==init[1:] for s in states):return True
    return False
if __name__=='__main__':
    G=0x9e3779b97f4a7c15; D=0x9e3779b8af1b4e65
    for n in (6,9,12):
        a=(30*n+32)//64;m=(1<<n)-1
        mix=lambda u:u^(u>>a)
        support={(mix((u+G)&m)-mix(u))&m for u in range(1<<n)}
        # Exhaustive against actual differential support for the small widths.
        for delta in (range(1<<n) if n<=9 else list(range(0,1<<n,17))):
            assert possible(n,a,G,delta)==(delta in support)
    print('native_witness_realizable',possible(64,30,G,D))
