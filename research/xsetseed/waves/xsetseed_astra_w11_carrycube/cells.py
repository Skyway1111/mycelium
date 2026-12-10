"""Audit entire selected true carry cubes, including their native 64-bit circuits."""
import argparse
import csv
from functools import reduce
from operator import xor
from pathlib import Path
import random
import sys
import numpy as np
from census import census, cube, parameters, K1, K2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'xsetseed_astra_w9_global'))
from fiber import Circuit, insert, matrix, transform


def sample_cells(n, family):
    a,b,g = parameters(n, family)
    hist = census(n,g)
    dimensions = [12,16,20] if n == 64 else [round(.314*n),round(.42*n)]
    for d in sorted(set(dimensions)):
        for rep in range(2 if n == 64 else 1):
            ordinal = random.Random(11_000*n+97*d+rep).randrange(hist[d])
            base,free = cube(n,g,d,ordinal)
            yield d,rep,base,free


def mixing(n, family, base, free):
    a,b,g = parameters(n, family)
    mask = (1<<n)-1
    rng = random.Random(944+n)
    ml,mh = matrix(n,rng),matrix(n,rng)
    bits = [i for i in range(n) if free>>i&1]
    ids = np.arange(1<<len(bits),dtype=np.uint64)
    u = np.full_like(ids,base)
    for k,i in enumerate(bits):
        u |= ((ids>>k)&1)<<i
    uh = (u+g)&mask
    assert np.all((u^uh) == (mask ^ free))
    A = lambda w,s:w^(w>>s)
    v,vh = A(u,a),A(uh,a)
    P = A(mask^free,a)
    assert np.all((v^vh) == P)
    y,yh = (v*K1)&mask, (vh*K1)&mask
    x,xh = (A(y,b)*K2)&mask, (A(yh,b)*K2)&mask
    delta = (yh-y)&mask
    # Every seed in the true trace, and every precision at small widths.
    diff = ((vh-v)&mask)
    origin = int(diff[0])
    rebuilt = np.full_like(ids,origin)
    for i in range(len(bits)):
        coef = (int(diff[1<<i])-origin)&mask
        rebuilt += ((ids>>i)&1)*coef
    assert np.array_equal(rebuilt & mask,diff)
    for p in (range(1,n+1) if n<64 else (1,10,27,45,63,64)):
        low = (1<<p)-1
        visible = P & (low>>1)
        active = free & (visible | (visible<<a))
        expected = 1<<active.bit_count()
        supp, freq = np.unique(delta & low,return_counts=True)
        assert len(supp)==expected and np.all(freq==len(ids)//expected)
        # Construct the fiber of a prescribed offset without searching a subset sum.
        index = (len(ids)*3)//7
        D = (int(delta[index]) * pow(K1,-1,1<<p)) & low
        word = ((P-D)&low)>>1
        assert not word & ~visible and not (P-D)&1
        v0 = int(v[0])
        fixed = value = 0
        for i in range(p-1):
            if not (visible>>i&1):
                continue
            flip = ((v0 ^ word)>>i)&1
            hits = ((1<<i)|(1<<(i+a))) & free
            if not hits:
                assert not flip
            else:
                assert hits.bit_count()==1
                if hits & fixed:
                    assert bool(value & hits)==bool(flip)
                fixed |= hits
                if flip: value |= hits
        assert fixed==active
        assert np.array_equal((u&fixed)==value,(delta&low)==delta[index]&low)
    def observe(word, rows):
        result = np.zeros_like(word)
        for j in range(0,n,8):
            table = np.array([sum((((k<<j)&row).bit_count()&1)<<i
                                  for i,row in enumerate(rows)) for k in range(256)],dtype=np.uint64)
            result ^= table[(word>>j)&255]
        return result
    return bits, ids, observe(x,ml)^observe(xh,mh), ml, mh


def basis(words,n,old=None):
    out = dict(old or {})
    # Stop after a short full-rank certificate when possible.
    for v in words[:2*n]:
        insert(out,int(v))
        if len(out)==n:
            return out
    rest=words[2*n:].copy()
    for i in sorted(out,reverse=True):
        rest ^= ((rest>>i)&1)*out[i]
    while np.any(rest):
        x = int(rest.max())
        j = x.bit_length()-1
        out[j]=x
        rest ^= ((rest>>j)&1)*x
    return out


def analyze(n,family,d,rep,base,free):
    a,b,g=parameters(n,family)
    bits, ids, syndrome, _, _ = mixing(n,family,base,free)
    coef=transform(syndrome)
    weight=np.bitwise_count(ids)
    high={}
    min_degree=-1
    for degree in range(d,-1,-1):
        high=basis(coef[weight==degree],n,high)
        if len(high)==n:
            min_degree=degree
            break
    star=[]
    for j in range(1,d):
        edge=(1<<j)|1
        star.append(len(basis(coef[(ids&edge)==edge],n)))
    cut=(1<<(d//2))-1
    full=(1<<d)-1
    mixed=basis(coef[((ids&cut)!=0)&((ids&(full^cut))!=0)],n)
    def quotient(word):
        for i in sorted(mixed,reverse=True):
            word ^= ((word>>i)&1)*mixed[i]
        return word
    target=int(syndrome[len(ids)//3])
    left=ids[:cut+1]
    right=ids[::cut+1]
    left_keys=quotient(syndrome[left])
    right_keys=quotient(syndrome[right]^int(syndrome[0])^target)
    # Actual bucket join on unary keys. Charge full truth-table construction separately.
    buckets={}
    for i,key in enumerate(left_keys):
        buckets.setdefault(int(key),[]).append(i)
    leaves=0
    hits=[]
    for hi,key in zip(right,right_keys):
        low=buckets.get(int(key))
        if low is not None:
            idx=int(hi)+np.array(low,dtype=np.int64)
            leaves+=len(idx)
            hits.extend(idx[syndrome[idx]==target])
    assert sorted(hits)==list(np.flatnonzero(syndrome==target))
    P=(free^((1<<n)-1))
    P^=P>>a
    visible=P&((1<<(b+(n-b)//2-1))-1)
    pair=(free & (free>>a)).bit_count()
    unary=d+(free>>a).bit_count()-2*pair
    return (n,family,d,rep,hex(base),hex(free),unary,pair,(free&(visible|(visible<<a))).bit_count(),
            int(weight[coef!=0].max()),min_degree,int(np.count_nonzero(coef)),
            int(np.bitwise_count(coef).sum()),min(star),n-len(mixed),leaves,len(hits))


def sat(n,family,d,rep,base,free,cap):
    from pysat.solvers import Solver
    a,b,g=parameters(n,family)
    bits,ids,syndrome,ml,mh=mixing(n,family,base,free)
    circ=Circuit(d)
    z={p:i+2 for i,p in enumerate(bits)}
    def branch(fixed):
        raw=[z.get(j,(fixed>>j)&1) for j in range(n)]
        v=circ.shiftxor(raw,a)
        return circ.mul(circ.shiftxor(circ.mul(v,K1),b),K2)
    left,right=branch(base),branch((base+g)&((1<<n)-1))
    def parity(row,word):
        return reduce(lambda x,y:circ.gate('^',x,y),(v for j,v in enumerate(word) if row>>j&1),0)
    outputs=[circ.gate('^',parity(l,left),parity(h,right)) for l,h in zip(ml,mh)]
    gates=circ.cone(outputs)
    clauses=[[-1],[2]]
    ands=xors=0
    for i in gates:
        if circ.ops[i] is not None:
            op,x,y=circ.ops[i]
            c,x,y=i+1,x+1,y+1
            if op=='&':
                ands+=1
                clauses.extend([[-c,x],[-c,y],[c,-x,-y]])
            else:
                xors+=1
                clauses.extend([[-x,-y,-c],[x,y,-c],[x,-y,c],[-x,y,c]])
    for mode,t in [('plant',int(syndrome[len(ids)//3])),('uniform',random.Random(835+n).getrandbits(n))]:
        with Solver(name='cadical195',bootstrap_with=clauses) as engine:
            for i,w in enumerate(outputs):
                engine.add_clause([(w+1) if t>>i&1 else -(w+1)])
            answers=[]
            exhausted=False
            while (budget:=cap-engine.accum_stats()['conflicts'])>0:
                engine.conf_budget(budget)
                result=engine.solve_limited()
                if result is not True:
                    exhausted=result is False
                    break
                model=set(engine.get_model())
                sol=sum(1<<i for i in range(d) if i+3 in model)
                assert syndrome[sol]==t and sol not in answers
                answers.append(sol)
                engine.add_clause([-(i+3) if sol>>i&1 else i+3 for i in range(d)])
            truth=np.flatnonzero(syndrome==t)
            if exhausted:
                assert sorted(answers)==list(truth)
            yield n,family,d,mode,ands,xors,len(clauses)+n,engine.accum_stats()['conflicts'],int(exhausted),len(answers),len(truth)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['anf','sat'])
    p.add_argument('widths',nargs='*',type=int)
    p.add_argument('--cap',type=int,default=5000)
    args=p.parse_args()
    out=csv.writer(sys.stdout,lineterminator='\n')
    if args.mode=='anf':
        out.writerow('n stride d rep base free unary xor_pair active_coarse max_degree min_row_degree vector_terms scalar_terms min_star additive_balanced join_leaves hits'.split())
    else:
        out.writerow('n stride d target ands xors clauses conflicts exhausted hits oracle'.split())
    for n in args.widths or [*range(12,25),64]:
        for family in ('prod','alt'):
            for cell in sample_cells(n,family):
                if args.mode=='anf':
                    out.writerow(analyze(n,family,*cell))
                elif cell[1]==0 and (cell[0]==round(.314*n) or n==64 and cell[0]==16):
                    out.writerows(sat(n,family,*cell,args.cap))
