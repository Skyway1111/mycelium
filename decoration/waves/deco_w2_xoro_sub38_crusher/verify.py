"""Compare the two independent CPU enumerators on planted and random restricted trees."""
import random
import subprocess
from circuit import HERE,setup
from joint import closure
from model import pack, trace

def recover(binary,args):
    output=subprocess.check_output([str(HERE/binary),*map(str,args)],text=True)
    lines=output.splitlines()
    return {tuple(int(x,16) for x in line.split()) for line in lines[:-1]},int(lines[-1].split()[1])

def check(packed):
    mode='packed' if packed else 'full'
    order=[int(v) for v in (HERE/(mode+'.order')).read_text().split()]
    _,_,forms,_,_=setup(packed)
    width_file='packed-static.set' if packed else 'best.set'
    certificate=list(map(int,(HERE/width_file).read_text().split()))
    for coords in (order,certificate):
        ok,extra=closure(packed,coords,2)
        assert ok and not extra
    rng=random.Random(961485+packed)
    totals=[0,0];sols=0
    for run in range(48):
        lo,hi=rng.getrandbits(64),rng.getrandbits(64)
        rec=trace(lo,hi,4 if packed else 2)
        r=[k['out'] for k in rec]
        label=[pack(r[i]>>32,r[i+1]>>32) for i in (0,2)] if packed else r
        values=lo | (hi<<64)
        for i,row in enumerate(rec):
            values|=(row['ca']|(row['cb']<<64))<<(128+128*i)
        transcript=sum(((forms[k]&values).bit_count()%2)<<d for d,k in enumerate(order))
        pins=len(order)-(9+run%5)
        if run%2:transcript=rng.getrandbits(pins)
        args=[*label,pins,transcript&((1<<64)-1),transcript>>64]
        straight,n=recover('packed_solver' if packed else 'xoro2_solver',['solve',*args])
        conditional,m=recover('conditional_packed' if packed else 'conditional',[mode+'.order','solve',*args,10])
        assert straight==conditional and (run%2 or (lo,hi) in straight)
        for l,h in straight:
            words=[k['out'] for k in trace(l,h,len(rec))]
            other=[pack(words[i]>>32,words[i+1]>>32) for i in (0,2)] if packed else words
            assert other==label
        totals[0]+=n;totals[1]+=m;sols+=len(straight)
    print(mode,'static widths',len(certificate),len(order),'48 cross-checked subtrees, solutions',sols,'exact traversal totals',*totals)

def collision():
    text=(HERE/'results'/'exact-full.txt').read_text().splitlines()
    start=text.index('solutions')
    count=int(text[start+1])
    states=[tuple(int(x,16) for x in line.split()) for line in text[start+2:start+2+count]]
    a,b=states
    mask=[((1<<64)-1)^(x^y) for x,y in zip(a,b)]
    label=[r['out'] for r in trace(*a,2)]
    assert [r['out'] for r in trace(*b,2)]==label
    got,n=recover('conditional',['full.order','state-mask',*label,*mask,*a])
    assert got==set(states)
    print('unaltered native full-word collision, both states recovered with',128-sum(x.bit_count() for x in mask),'original-state bits free,',n,'adaptive nodes')

if __name__=='__main__':
    check(False);check(True)
    if (HERE/'results'/'exact-full.txt').is_file():collision()
