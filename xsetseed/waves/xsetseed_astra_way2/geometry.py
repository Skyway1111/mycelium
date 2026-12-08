"""Exact contiguous windows, checked support witnesses, random-code counts and a BCH counterexample."""
from instance import *
from design import words_for
from math import comb,prod,ceil
from collections import Counter

def bch():
    # GF(128), polynomial x^7+x+1. Construct lcm of the root classes 1 through 18.
    powers=[1]
    for _ in range(126):
        x=powers[-1]<<1;powers.append(x^(0x83 if x>=128 else 0))
    assert len(set(powers))==127 and powers[-1]==0x41
    logs={v:i for i,v in enumerate(powers)}
    def mul(x,y):return powers[(logs[x]+logs[y])%127] if x and y else 0
    ex=set()
    for j in range(1,19):
        i=j
        while i not in ex:ex.add(i);i=(2*i)%127
    coeff=[1]
    for i in sorted(ex):
        new=[0]*(len(coeff)+1)
        for j,c in enumerate(coeff):new[j]^=mul(powers[i],c);new[j+1]^=c
        coeff=new
    assert set(coeff)<={0,1}
    g=sum(c<<j for j,c in enumerate(coeff))
    rows=[g<<j for j in range(64)]
    rows=[r|((r.bit_count()%2)<<127) for r in rows]
    assert len(basis(rows))==64
    return dict(field_poly='0x83',g=hex(g),degree=len(ex),underlying_dimension=127-len(ex),
                extended_subcode_dimension=64,distance_lower_bound=20)

def info():
    rows,_=make(64);words=words_for(64)
    windows={k:{} for k in REPORT_K}
    def offer(key,score,spec,mask):
        dim=len(short(rows,mask))
        for k in REPORT_K:
            if dim>=k and (key not in windows[k] or score<windows[k][key][0]):
                windows[k][key]=[score,spec,dim]
    for a in range(65):
        low=(1<<a)-1;offer('prefix',a,[0,a],low|(low<<64))
        for start in range(65-a):
            mask=low<<start
            offer('contiguous',a,[start,start+a],mask|(mask<<64))
        for b in range(65):
            offer('asymmetric_prefix',a+b,[a,b],low|(((1<<b)-1)<<64))
    sparse=[]
    for w in words:
        if len(basis(sparse+[w]))>len(sparse):sparse.append(w)
    for k in REPORT_K:
        v=sparse[k-1];wins=windows[k]
        s=0
        for q in sparse[:k]:s|=q
        wins['independent_weight']=v.bit_count();wins['light_basis_union']=s.bit_count()
        wins['basis']=list(map(hex,sparse[:k]))
        if k==1:best=words[0]
        elif k==2:
            best=min((a|b for i,a in enumerate(words) for b in words[:i]),key=int.bit_count)
        else:
            file=ROOT/f'flat{k}.txt'
            line=file.read_text().splitlines()[-1].split()
            best=int(line[3],16)|(int(line[2],16)<<64)
            for path in ROOT.glob(f'sub{k}_*.txt'):
                parts=path.read_text().split()
                if len(parts)==4:
                    w=int(parts[3],16)|(int(parts[2],16)<<64)
                    if w.bit_count()<best.bit_count():best=w
        assert len(short(rows,best))>=k
        wins['support_witness']=[best.bit_count(),hex(best),list(map(hex,short(rows,best)[:k]))]
    return windows

def random_prefix():
    rng=random.Random(4180121);out={k:Counter() for k in REPORT_K}
    for _ in range(64):
        while True:
            rows=[rng.getrandbits(128) for _ in range(64)]
            if len(basis(rows))==64:break
        done=set()
        for p in range(24,41):
            s=(1<<p)-1;d=len(short(rows,s|(s<<64)))
            for k in REPORT_K:
                if k not in done and d>=k:out[k][p]+=1;done.add(k)
        assert len(done)==len(REPORT_K)
        # p<24 is checked explicitly so the histogram is exact per instance.
        s=(1<<23)-1;assert not short(rows,s|(s<<64))
    return out

if __name__=='__main__':
    result=dict(bch=bch(),windows=info(),random_prefix=random_prefix())
    print(json.dumps(result,indent=2))
