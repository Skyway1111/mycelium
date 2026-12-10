"""Period insertion and binary polynomial-rank certificate for full asymptotic hull."""
from random import Random
from tiles import packed,insert,TAP

D=8
LANE=16
ALL=(1<<(64*LANE))-1
MASK=packed([255]*64,LANE)
K1=packed([int(j in (0,3,11,57)) for j in range(64)],LANE)
K2=packed([TAP>>j&1 for j in range(64)],LANE)
ZERO=(0,)*5

def step(v,g,state):
    ca,cl,dl,ch,dh=state
    u=v^(v>>(30*LANE))
    add=u+g+ca
    uh=add&MASK
    high=uh^(uh>>(30*LANE))
    def branch(raw,k,l):
        p1=raw*K1+k
        y=p1&MASK
        p2=(y^(y>>(27*LANE)))*K2+l
        return p2&MASK,(p1>>D)&MASK,(p2>>D)&MASK
    xl,cl,dl=branch(v,cl,dl)
    xh,ch,dh=branch(high,ch,dh)
    return ((add>>D)&MASK,cl,dl,ch,dh), xl|(xh<<(64*LANE))

def cycle(g,with_initial=False):
    state=ZERO
    for _ in range(200):
        end=state
        for t in range(8):
            end,_=step(0,g,end)
            if t==3:middle=end
        init=tuple((v<<LANE)&ALL for v in end)
        if init==state:
            repeated,out=step(0,g,middle)
            assert repeated==middle
            return (middle,out,state) if with_initial else (middle,out)
        state=init
    raise RuntimeError("limb boundary carries failed to settle")

def certify(seed,tries=3000):
    rng=Random(seed)
    ds=[rng.randrange(1,255) for _ in range(64)]
    g=packed(ds,LANE)
    base,origin=cycle(g)
    basis={}
    successes=0
    maxlen=0
    for _ in range(tries):
        state=base
        v=packed([rng.getrandbits(D) for _ in range(13)],LANE)<<(47*LANE)
        val=0
        for t in range(10):
            state,out=step(v if t==0 else 0,g,state)
            val^=out^origin  # Evaluation at z=1
            if state==base:break
        if state!=base:continue
        successes+=1
        maxlen=max(maxlen,t+1)
        insert(basis,val)
        if len(basis)==108*D:break
    return len(basis),successes,maxlen

def direct_test(periods,seed=901):
    rng=Random(seed)
    ds=[rng.randrange(1,255) for _ in range(64)]
    g=packed(ds,LANE)
    _,_,state=cycle(g,True)
    initial=state
    m=D*periods
    mask=(1<<(64*m))-1
    stride=packed([v*((1<<m)-1)//255 for v in ds],m)
    k1=sum(1<<(j*m) for j in (0,3,11,57))
    k2=sum(1<<(j*m) for j in range(64) if TAP>>j&1)
    raw=lambda u:u^(u>>(30*m))
    def output(v):
        y=(k1*v)&mask
        return (k2*(y^(y>>(27*m))))&mask
    def unpack(v):
        return packed([(v>>(LANE*j))&255 for j in range(64)],m)
    digits=packed([rng.getrandbits(D) for _ in range(13)],LANE)<<(47*LANE)
    z=unpack(digits)<<(D*4)
    u=z^(z>>(30*m))
    vhigh=raw((u+stride)&mask)
    assert raw(u)==z and (vhigh^raw(stride))&((1<<(17*m))-1)==0
    left=right=0
    for t in range(periods):
        state,word=step(digits if t==4 else 0,g,state)
        left|=unpack(word)<<(D*t)
        right|=unpack(word>>(64*LANE))<<(D*t)
    assert (left,right)==(output(z),output(vhigh))
    assert tuple((v<<LANE)&ALL for v in state)==initial

if __name__=='__main__':
    for t in (8,12,24):direct_test(t)
    result=certify(901)
    assert result==(864,866,3)
    print('seed=901, rank=%d, reset pulses=%d, maximum duration=%d'%result)
