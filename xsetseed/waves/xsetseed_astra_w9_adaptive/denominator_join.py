"""Stride-independent exact candidate recovery on the single varying-mask family."""
from bisect import bisect_left
from random import Random
import json

from certificates import circular, unshift


def recover(k, stride):
    n, b, q, inv = 64, 27, 8191, 31489458901606399
    N, order, B = 1 << k, 1 << n, 1 << b
    h = min(k,n-2*b)
    H, C = 1 << h, 1 << (k-h)
    r1, r2 = 1, 32
    p2 = (q*inv-B*r2-r1)//(B*B)
    p1 = B*p2+r2
    modulus = q*N
    # Integer nearest rational phase on the circle.
    wanted = ((stride*modulus+order//2)//order) % modulus
    radius = 2*((1 << 34)-1)
    err_num = order*(2*r1*B+B*r2+r1)
    err = (err_num+B*B*q-1)//(B*B*q)
    assert (radius+err)*2*modulus < order
    if circular(stride*modulus-wanted*order, order*modulus) > (radius+err)*modulus:
        return []
    shifts = []
    inv_tail = pow(q*inv,-1,C)
    inv_p1 = pow(p1,-1,q)
    for low_x in range(1-C,C):
        low_t = (wanted-p1*low_x)*inv_tail % C
        for tt in range(low_t-C,C,C):
            if abs(tt)>=C:
                continue
            remain=(wanted-q*inv*tt-p1*low_x)//C
            for top in range(1-H,H):
                x0 = (remain-p2*top)*inv_p1 % q
                for x in (x0,x0-q):
                    if abs(x)>=H or ((q*inv+p2)*top+p1*x-remain) % (q*H):
                        continue
                    dt,dx = C*top+tt, C*x+low_x
                    raw=(dt << (n-k))+(dx << (n-k-b))+(top << max(0,n-k-2*b))
                    if circular(inv*raw-stride,order)<=radius:
                        shifts.append((tt,low_x,top,x))
    return shifts


def reporter(left,right,k,shifts):
    # Handle signed differences independently on the clipped tail and upper chunk.
    from collections import defaultdict
    cut=max(0,k-10)
    leaves=defaultdict(list)
    for j,y in enumerate(right):
        leaves[y].append(j)
    edges=set()
    entries=0
    for lt,lx,ht,hx in shifts:
        dt=((ht % (1<<(k-cut)))<<cut) | (lt % (1<<cut))
        dx=((hx % (1<<(k-cut)))<<cut) | (lx % (1<<cut))
        lower_end = int(lt<0) | (int(lx<0)<<1)
        upper_end = int(ht<0) | (int(hx<0)<<1)
        # State is the pair of carries into the word additions T+dt and (T xor A)+dx.
        transitions = {}
        for i in range(k):
            for a in (0,1):
                for b in (0,1):
                    for g in range(4):
                        dest=0
                        for t in (0,1):
                            tbit=t+((dt>>i)&1)+(g&1)
                            xbit=(t^a)+((dx>>i)&1)+(g>>1)
                            if ((tbit^b^xbit)&1): continue
                            nxt=(tbit>>1) | ((xbit>>1)<<1)
                            if cut and i+1==cut:
                                if nxt!=lower_end: continue
                                nxt=0
                            dest |= 1<<nxt
                        transitions[i,a,b,g]=dest
        levels=[{} for _ in range(k+1)]
        terminal=[1<<upper_end]
        levels[k]={y:terminal for y in leaves}
        entries+=bool(leaves)
        for i in reversed(range(k)):
            children=levels[i+1]
            by_shape={}
            before={(a,b):[sum(1<<g for g in range(4) if transitions[i,a,b,g]&ss)
                            for ss in range(16)] for a in (0,1) for b in (0,1)}
            for parent in {child & ((1<<i)-1) for child in children}:
                rows=(children.get(parent),children.get(parent | (1<<i)))
                shape=tuple(id(row) for row in rows)
                dest=by_shape.get(shape)
                if dest is None:
                    dest=[0]*(1<<(k-i))
                    for b,row in enumerate(rows):
                        if row is None: continue
                        for a in (0,1):
                            pre=before[a,b]
                            for suf,ss in enumerate(row):
                                dest[2*suf+a] |= pre[ss]
                    by_shape[shape]=dest
                    entries+=len(dest)
                levels[i][parent]=dest
        for j,x in enumerate(left):
            def walk(i,prefix,states):
                row=levels[i].get(prefix)
                if row is None or not row[x>>i]&states: return
                if i==k:
                    edges.update((j,r) for r in leaves[prefix])
                    return
                bit=(x>>i)&1
                for b in (0,1):
                    dest=0
                    for g in range(4):
                        if states&(1<<g): dest |= transitions[i,bit,b,g]
                    if dest: walk(i+1,prefix | (b<<i),dest)
            walk(0,0,1)
    return edges,entries


def audit(k):
    rng=Random(41100+k)
    n,b=64,27
    order=1<<n
    inv=31489458901606399
    inv2=1+order//2
    radius=2*((1<<34)-1)
    N=1<<k
    left,right=[[rng.randrange(N) for _ in range(40)] for _ in range(2)]
    def physical(mask,top):
        y0=mask << (n-k-b)
        xlow=inv2*(y0^(y0>>b)) % (1<<(n-k))
        w=inv2*(xlow | (top<<(n-k))) % order
        return inv*unshift(w,b,n)%order
    rs=sorted((physical(mask,t),i) for i,mask in enumerate(right) for t in range(N))
    coords=[v for v,i in rs]
    ls=[(physical(mask,t),i) for i,mask in enumerate(left) for t in range(N)]
    def reference(stride):
        edges=set()
        for v,i in ls:
            start=(v+stride-radius)%order
            idx=bisect_left(coords,start)
            if idx==len(rs): idx=0
            while (coords[idx]-start)%order<=2*radius:
                edges.add((i,rs[idx][1]))
                idx=(idx+1)%len(rs)
        return edges
    for l,r,tl,tr,noise in ((2,7,N-1,1,radius),(0,5,0,N-1,-radius),(1,2,7,7,0),
                             (3,4,N//2+1,N//3,19),(0,0,0,0,rng.randrange(order))):
        stride=(physical(right[r],tr)-physical(left[l],tl)+noise)%order
        shifts=recover(k,stride)
        edges,entries=reporter(left,right,k,shifts)
        assert edges==reference(stride)
        print(json.dumps(dict(k=k,stride=stride,candidates=len(shifts),entries=entries,edges=len(edges))))


def full_inputs():
    inv1=31489458901606399
    radius=2*((1<<34)-1)
    for k in (9,10,11):
        N=1<<k
        labels=list(range(N))
        # Signed boundary, a nonzero clipped tail, and a small nonempty result.
        a,b,t,u=3,7,N-5,6
        def value(mask,top):
            first=64-k-27
            y=(top<<(64-k))+((top^mask)<<first)+((top>>max(0,k-10))<<max(0,10-k))
            return inv1*y
        stride=(value(b,u)-value(a,t)+radius)%(1<<64)
        shifts=recover(k,stride)
        edges,entries=reporter(labels,labels,k,shifts)
        assert (a,b) in edges
        print(k,stride,len(shifts),entries,len(edges))
        for x,y in sorted(edges): print(x,y)


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--full"]:
        full_inputs()
    else:
        for k in (9,10,11):
            audit(k)
