"""Binary column elimination with 8-bit panels for the two full native fibers."""
from itertools import combinations
from fibers import fiber, NATIVE, TAP

class Basis:
    def __init__(self,h):
        self.blocks=[{} for _ in range((h+7)//8)]
        self.cache=[None]*len(self.blocks)
        self.rank=0

    def add(self,x):
        while x:
            i=(x.bit_length()-1)//8
            key=x>>(i*8)
            cache=self.cache[i]
            if cache is not None:
                x ^= cache[key]
                continue
            b=self.blocks[i]
            shift=key.bit_length()-1
            if shift in b:
                x ^= b[shift]
                continue
            b[shift]=x
            self.rank+=1
            if len(b)==8:
                tab=[0]*256
                for k in range(1,256):
                    v=b[k.bit_length()-1]
                    tab[k]=v^tab[k^(v>>(i*8))]
                self.cache[i]=tab
            return True
        return False

def dims(xs,n):
    h=len(xs)
    cols=[int.from_bytes(bytes(sum(((x>>i)&1)<<k for k,x in enumerate(xs[j:j+8])) for j in range(0,h,8)),'little') for i in range(2*n)]
    b=Basis(h)
    b.add((1<<h)-1)
    coords=[v for v in cols if b.add(v)]
    out=[1,b.rank]
    for deg in (2,3):
        for mon in combinations(coords,deg):
            v=mon[0]&mon[1]
            if deg==3:v &= mon[2]
            b.add(v)
            if b.rank==h:break
        out.append(b.rank)
        if b.rank==h:break
    return out

if __name__=='__main__':
    for mult in [NATIVE,TAP]:
        for mode in ['small','planted']:
            c,xs=fiber(64,mult,mode=mode)
            print(hex(mult),mode,c,len(xs),dims(xs,64),flush=True)
