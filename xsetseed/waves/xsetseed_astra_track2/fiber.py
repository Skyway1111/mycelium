"""Construct exact affine fixed-carry, fixed-modular-difference fibers; test cube integrals."""
import json, random
import numpy as np
from model import G,K1,K2,parameters,pair,pivots,dense,project

def fiber(u,n):
    mask,a,b=parameters(n)
    h=(u+G)&mask
    diff=h^u
    carry=diff^(G&mask)
    fixed=(carry^G)&(mask>>1)
    beta=(diff^(diff>>a))&(mask>>1)
    piv={}
    kernel=[]
    for j in range(n):
        if fixed>>j&1: continue
        bit=1<<j
        y=(bit^(bit>>a))&beta
        v=bit
        while y:
            k=y.bit_length()-1
            if k not in piv:
                piv[k]=y,v
                break
            yp,vp=piv[k];y^=yp;v^=vp
        else:kernel.append(v)
    return kernel

def masks(words):
    z=np.array([0],dtype=np.uint64)
    for w in words:z=np.concatenate((z,z^np.uint64(w)))
    return z

def experiment():
    rng=random.Random(225671);n=64;rows,_=dense(n,1)
    mask,a,b=parameters(n);out=[]
    def mix(x):
        y=(x^(x>>a))*K1
        return (y^(y>>b))*K2
    for q in (6,10,14,18):
        for trial in range(3):
            while True:
                u=rng.getrandbits(n); k=fiber(u,n)
                if len(k)>=q+8:break
            rng.shuffle(k)
            direction=masks(k[:q])
            values=[]; syn=[]; closures_x=0;closures_m=0; largest_bias=0
            yl,yh,*_=pair(u,64);delta=(yh-yl)&mask
            for selector in rng.sample(range(1<<(len(k)-q)),192):
                offset=u
                for j,w in enumerate(k[q:]):
                    if selector>>j&1:offset^=w
                us=direction^np.uint64(offset); hs=us+G
                mid_l=(us^(us>>a))*K1;mid_h=(hs^(hs>>a))*K1
                assert np.all(mid_h-mid_l==delta)
                left=(mid_l^(mid_l>>b))*K2;right=(mid_h^(mid_h>>b))*K2
                # Opposite pairs along the first direction, once per unordered pair.
                dif=left^right; dmod=right-left
                closures_x += int(np.sum(dif[::2]==dif[1::2]))
                closures_m += int(np.sum(dmod[::2]==dmod[1::2]))
                vv=int(np.bitwise_xor.reduce(left))|(int(np.bitwise_xor.reduce(right))<<64)
                values.append(vv);syn.append(project(vv,rows))
            out.append(dict(q=q,trial=trial,base=hex(u),dim=len(k),delta=hex(delta),directions=list(map(hex,k[:q])),
                            cosets=len(values),pair_integral_rank=len(pivots(values)),projected_integral_rank=len(pivots(syn)),
                            quartet_count=len(values)*(1<<(q-1)),xor_closures=closures_x,mod_closures=closures_m))
    return out
if __name__=='__main__':print(json.dumps(experiment(),indent=1))
