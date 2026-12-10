"""Certify mixed-branch physical affine ranks in guarded, independently repeatable tiles."""
from random import Random
from tiles import packed,insert,TAP

FIRST=[0,3,11,57]
def tile(width,attempts,seed=917,repeats=1):
    rng=Random(seed)
    bits=width-8
    stride=[rng.getrandbits(bits) for _ in range(64)]
    limb=width*repeats
    strideword=packed([sum(v<<(t*width) for t in range(repeats)) for v in stride],limb)
    k1=sum(1<<(limb*j) for j in FIRST)
    k2=sum(1<<(limb*j) for j in range(64) if TAP>>j&1)
    mask=(1<<(64*limb))-1
    short=(1<<(17*limb))-1
    def raw(u):return u^(u>>(30*limb))
    def out(v):
        y=(v*k1)&mask
        return ((y^(y>>(27*limb)))*k2)&mask
    raw0=raw(strideword)
    base=out(raw0)
    basis={}
    for _ in range(attempts):
        words=[rng.getrandbits(bits) for j in range(13)]
        local=packed(words,limb)<<(47*limb)
        for t in range(repeats):
            v=local<<(t*width)
            u=v^(v>>(30*limb))
            assert raw(u)==v
            high=raw((u+strideword)&mask)
            assert not ((raw0^high)&short)
            insert(basis,out(v)|((out(high)^base)<<(64*limb)))
    return len(basis)

if __name__=='__main__':
    for w in (16,24,32):
        rank=tile(w,120*w)
        print(w,rank,rank/w,flush=True)
    assert tile(16,1920,repeats=2)==2*tile(16,1920)
