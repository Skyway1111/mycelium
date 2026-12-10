"""Exact dyadic-window costs, four-list witnesses, and barometers for sparse directions."""
import json
import math
import random

K1 = 0xbf58476d1ce4e5b9
K2 = 0x94d049bb133111eb
G = 0x9e3779b97f4a7c15


def shift(v, b):
    return v ^ (v >> b)


def inverse(v, b):
    while v >> b:
        v ^= v >> b
        b *= 2
    return v


def envelope(n, b, unknown):
    out = 0
    while unknown:
        out |= unknown
        unknown >>= b
    return out


def rank(rows):
    basis = {}
    for row in rows:
        while row:
            i = row.bit_length() - 1
            if i not in basis:
                basis[i] = row
                break
            row ^= basis[i]
    return len(basis)


def reverse(x, n):
    return int(f'{x:0{n}b}'[::-1], 2)


def audit(n):
    rng = random.Random(12911+n)
    a, b = (30*n+32)//64, (27*n+32)//64
    mask = (1<<n)-1
    q = pow(K2, -1, 1<<n)
    p = pow(K1, -1, 1<<n)
    scores = []
    for k in range(n+1):
        unknown = ((1<<k)-1)<<(n-k)
        env = envelope(n, b, unknown)
        losses = [max(n-k, n+min(0, n-a+(env & ((1<<m)-1)).bit_count()-m)) for m in range(n+1)]
        assert losses[n] == min(losses) == losses[n-k]
        scores.append(losses[n])
        for bit in range(n):
            if unknown & (1<<bit):
                assert inverse(1<<bit,b) & ~env == 0
    h=max(1,a//4)
    def graph(x):
        y=reverse(x,n)
        return y ^ ((y>>h)&1)
    u,v=1<<(n-1),1<<(n-h-1)
    gu,gv=graph(u),graph(v)
    assert gu&gv==1
    mixed=q*(graph(u^v)-gu-gv+graph(0)) & mask
    assert mixed==(-2*q)&mask
    assert rank([graph(1<<i) for i in range(n)])==n
    assert min((q*e)&mask for e in [2])>0
    for _ in range(1200):
        z = rng.getrandbits(n)
        u,v=rng.getrandbits(n),rng.getrandbits(n)
        lhs=q*((z^u^v)-(z^u)-(z^v)+z)&mask
        uv=u&v
        rhs=-2*q*(uv-2*(uv&z))&mask
        assert lhs==rhs and ((lhs&-lhs)==((2*(uv&-uv))&mask))
    tiny=0
    while sum(math.comb(2*n,t) for t in range(1,tiny+2)) < (1<<n)-1:
        tiny+=1
    live=max(n-2*b-h,0)
    for _ in range(2000):
        x=rng.getrandbits(n)
        top=rng.getrandbits(h)<<(n-h)
        v0=p*inverse(q*x & mask,b)&mask
        v1=p*inverse(q*(x^top) & mask,b)&mask
        assert ((v0^v1)&((1<<live)-1))==0
    return dict(n=n,a=a,b=b,integer_cost=min(scores),best_k=[i for i,t in enumerate(scores) if t==min(scores)],
                dyadic_models=(n+1)**2,mixed_numerical=mixed,mixed_v2=1,
                uniform_GV_guaranteed_distance=tiny+1,
                live_prefix=live,mixed_rectangle_checks=1200,native_literal_prefix_checks=2000)


def reed_muller():
    monomials=[v for v in range(128) if v.bit_count()<=3]
    rows=[sum(1<<x for x in range(128) if x&m==m) for m in monomials]
    basis={}
    for row in rows:
        while row.bit_length()-1 in basis:
            row ^= basis[row.bit_length()-1]
        basis[row.bit_length()-1]=row
    info=sum(1<<i for i in basis)
    assert len(basis)==64 and rank([row & info for row in rows])==64
    assert rank([row & ~info for row in rows])==64
    assert min(row.bit_count() for row in rows)==16
    return dict(n=64,first_information_set=hex(info),complementary_ranks=[64,64],minimum_distance=16)


if __name__=='__main__':
    for n in [*range(12,29),64]:
        print(json.dumps(audit(n)))
    print(json.dumps(reed_muller()))
