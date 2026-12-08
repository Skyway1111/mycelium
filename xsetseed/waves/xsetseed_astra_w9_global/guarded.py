"""Check the replicated physical simplex with an independent long-label slab."""
from pathlib import Path
from random import Random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xsetseed_astra_w8_circuit'))
from growing import FIRST, tile
from tiles import TAP, packed

def local(width, digits, stride):
    n=64*width
    mask=(1<<n)-1
    v=packed(digits,width)
    u=v^(v>>(30*width))^(v>>(60*width))
    sh=(u+packed(stride,width))&mask
    second=sh^(sh>>(30*width))
    def out(raw):
        k1=sum(1<<(j*width) for j in FIRST)
        k2=sum(1<<(j*width) for j in range(64) if TAP>>j&1)
        y=(raw*k1)&mask
        return ((y^(y>>(27*width)))*k2)&mask
    return [v&((1<<(47*width))-1),second&((1<<(17*width))-1),out(v),out(second)]


def extract(word,width,offset,bits):
    return packed([(word>>(j*width+offset))&((1<<bits)-1) for j in range(64)],bits)


if __name__=='__main__':
    assert tile(24,2880)==2079
    rng=Random(917)
    stride=[rng.getrandbits(16) for _ in range(64)]
    for k in (2,4):
        m=30*k
        for _ in range(12):
            labels=[rng.getrandbits(6*k-8) if j<47 else 0 for j in range(64)]
            digits=[x<<(24*k) for x in labels]
            gs=[sum(x<<(24*i) for i in range(k)) for x in stride]
            expected=[]
            for i in range(k):
                pulse=[rng.getrandbits(16) if 47<=j<60 else 0 for j in range(64)]
                expected.append(local(24,pulse,stride))
                digits=[x|(y<<(24*i)) for x,y in zip(digits,pulse)]
            seen=local(m,digits,gs)
            for i,parts in enumerate(expected):
                assert [extract(x,m,24*i,24) for x in seen]==parts
            assert [extract(x,m,24*k,6*k) for x in seen]==local(6*k,labels,[0]*64)
    print('One-tile affine rank 2079. All 24 mixed-label product checks passed.')
