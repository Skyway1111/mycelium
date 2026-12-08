import csv
from collections import Counter
G=0x9e3779b97f4a7c15
def extensions(states,i):
    d=[0,0]
    for q in range(8):
        if not (states>>q)&1: continue
        low,high,borrow=q&1,(q>>1)&1,q>>2
        for x in range(2):
            for y in range(2):
                a=x+low+((G>>i)&1)
                b=y+high+((G>>(30+i))&1)
                digit=((a^b)&1)-(x^y)-borrow
                nex=(a>>1)|((b>>1)<<1)|((digit<0)<<2)
                d[digit%2]|=1<<nex
    return d
def counts():
    # For every m<=20, the gap bits of G contain both a zero and a one.
    gap=(G>>20)&1023
    assert 0<gap<1023
    c=Counter({(1<<0)|(1<<2):1})
    for i in range(20):
        nxt=Counter()
        for q,k in c.items():
            for new in extensions(q,i):
                if new:nxt[new]+=k
        c=nxt
        yield i+1,len(c),sum(c.values())
if __name__=='__main__':
    with open('offset64.csv','w') as fp:
        w=csv.writer(fp);w.writerow(('m','subsets','classes'));w.writerows(counts())

