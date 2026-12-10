"""Price overlapping seven-site score factors, with conditional moment normalization on the shared bits."""
from functools import cache
from itertools import product
from fractions import Fraction as Q
import argparse,csv,sys
import numpy as np
from structural import HERE
W22=HERE.parent/'xsetseed_astra_w22_periodic_scores';sys.path.insert(0,str(W22))
from graph import canonical,shear,orbit
from proofs import PROB,DEN,ENT,PRICE,power_bounds,law,log_counts
SCALE=PROB*ENT

def upper_moment(U):
    powers=np.array(power_bounds(),dtype=np.int64);ex,rr=np.divmod(U,DEN//8)
    if int(ex.min()) < -25 or int(ex.max()) > 10:raise ValueError('range')
    down=np.maximum(0,-ex)
    return ((powers[rr]+(1<<down)-1)>>down)<<np.maximum(0,ex)

def normalize(U,d,upper):
    if not d:return U
    M=1<<d;C=U.copy();zz=np.arange(128);classes=(zz>>(7-d)) if upper else zz%(1<<d)
    for c in range(M):
        vals=U[classes==c];est=np.ceil(np.log2(np.exp2(vals*8/DEN).mean(0))*DEN/8).astype(np.int64)+1
        vals=vals-est
        while True:
            bad=upper_moment(vals).sum(0)>len(vals)*(1<<42)
            if not bad.any():break
            vals[:,bad]-=1
        C[classes==c]=vals
    return C

@cache
def objects(s,t,d,upper,quarter):
    _,_,mx,my,active=canonical(7,s,t);rr=np.arange(128)
    with np.load(HERE/'score7.npz') as st:
        A=st['U'][rr^mx].astype(np.int64);B=st['V'][shear(rr^my,7,active)].astype(np.int64)
    assert quarter==4 or d
    A=normalize((quarter*A)//4,d,upper);B=normalize((quarter*B)//4,d,upper)
    # The common factor has unit p-moment on every conditioned slice, label by label.
    if not d:assert max(upper_moment(U).sum(0).max() for U in (A,B))<=128*(1<<42)
    mask=127;x,y=np.indices((128,128));P=x^y;Qy=np.zeros((128,128),bool)
    for i,j in product(range(2),repeat=2):Qy[P,((x+s+i)^(y+t+j))&mask]=True
    left,right=np.where(Qy);cost=np.zeros((128,128,5),np.int64);logs=log_counts(A.shape[1]);e=ENT//DEN
    for j in range(0,len(left),128):
        u,v=left[j:j+128],right[j:j+128];a,b=A[u],B[v];w=law(a,b)
        L=(w*a).sum(1)*e;R=(w*b).sum(1)*e;H=(w*logs[w]).sum(1)
        cost[u,v]=np.stack((10*L-H,10*R-H,2*L,2*R,2*np.maximum(L,R)),1)
    return cost

@cache
def parts(s,t,d,side,conditional,quarter):
    table=objects(s,t,d if conditional else 0,side==0,quarter)
    S=1<<d;o=7-d;tail=(1<<o)-1;V=4*S*S
    component=np.repeat(np.array([[2**60]*4+[-2**60]],np.int64),V,axis=0)
    used=np.zeros(V,bool)
    def add(tag,x,y):
        v=table[x,y];assert np.all(np.any(v!=0,axis=-1))
        for j in range(4):np.minimum.at(component[:,j],tag,v[...,j])
        np.maximum.at(component[:,4],tag,v[...,4]);used[tag]=True
    if side==0:
        a,b=np.indices((128,128));x=a^b
        for i,j in product(range(2),repeat=2):
            p=a+s+i;q=b+t+j;y=(p^q)&127;c=(p>>7)+2*(q>>7)
            tag=((x>>o)*S+(y>>o))*4+c;add(tag,x,y)
    else:
        # Store only actually reachable (common symbol, outgoing carry) triples.
        a,b=np.indices((S,S));both=a^b;seen=set()
        for i,j in product(range(2),repeat=2):
            p=a+(s%S)+i;q=b+(t%S)+j
            seen.update(zip(both.ravel(),((p^q)&(S-1)).ravel(),((p>>d)+2*(q>>d)).ravel()))
        a,b=np.indices((1<<o,1<<o));x=a^b
        for u,v,c in seen:
            y=((a+(s>>d)+(c&1))^(b+(t>>d)+(c>>1)))&tail
            tag=(u*S+v)*4+c;yy=(y<<d)+v;xx=(x<<d)+u
            w=table[xx,yy];assert np.all(np.any(w!=0,axis=-1));component[tag,:4]=w[...,:4].min((0,1));component[tag,4]=w[...,4].max();used[tag]=True
    return component,used

def price(s,t,d,orientation,quarter):
    a,m=parts(s%128,t%128,d,0,orientation==0,quarter if orientation==0 else 4)
    b,n=parts(s>>(7-d),t>>(7-d),d,1,orientation==1,quarter if orientation==1 else 4)
    assert np.all(n[m]);full=(a+b)[m];return int(full[:,:4].min()),max(0,int(full[:,4].max()))

def run(all_words):
    keys=orbit(7,0,0)
    with (HERE/'seam-prices.csv').open('w') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow('width s t overlap conditioned_side quarter gain_numerator cut_numerator denominator microbits_floor'.split())
        for d in (4,3,2,1,0):
            L=14-d;sizes=(1<<d)-1
            words={(a|(c<<(7-d)),b|(e<<(7-d))) for (a,b),(c,e) in product(keys,repeat=2) if (a>>(7-d),b>>(7-d))==(c&sizes,e&sizes)}
            words=sorted({canonical(L,s,t)[:2] for s,t in words})
            # Canonicalizing the union may change either 7-bit orbit. Keep physical representatives.
            choices=[(s,t) for s,t in words if canonical(7,s&127,t&127)[:2]==(0,0) and canonical(7,s>>(7-d),t>>(7-d))[:2]==(0,0)]
            if not all_words:choices=choices[:4]
            for s,t in choices:
                options=((side,q) for side in (0,1) for q in (1,2,3,4)) if d else [(1,4)]
                best=None
                for side,q in options:
                    g,c=price(s,t,d,side,q);r=(g,-c,side,q)
                    if best is None or r>best:best=r
                g,neg,side,q=best;out.writerow([L,s,t,d,side,q,g,-neg,SCALE,g*PRICE//SCALE]);f.flush()
            print(L,len(choices),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');run(p.parse_args().all)
