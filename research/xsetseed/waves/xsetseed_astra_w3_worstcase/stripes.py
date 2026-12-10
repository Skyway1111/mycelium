"""Boundary-conditioned meet-in-the-middle; exhaustively certify small shards."""
from itertools import product
import json
G=0x9e3779b97f4a7c15
K1=0xbf58476d1ce4e5b9
K2=0x94d049bb133111eb
def mask(n):return (1<<n)-1
def mix(u,n,a,b,k,j):
    y=((u^(u>>a))*k)&mask(n)
    return ((y^(y>>b))*j)&mask(n)
class Stripes:
    def __init__(self,n,colors,g=G,k1=K1,k2=K2):
        self.n=n;self.mask=mask(n);self.a=(30*n+32)//64;self.b=(27*n+32)//64
        self.g=g&self.mask;self.k=k1&self.mask;self.j=k2&self.mask
        self.colors=colors
        self.parts=[(p,i-p,colors[p]) for p,i in zip([0]+[i for i in range(1,n) if colors[i]!=colors[i-1]],
                    [i for i in range(1,n) if colors[i]!=colors[i-1]]+[n])]
        self.cm=[sum(1<<i for i,c in enumerate(colors) if c==x) for x in (0,1)]
        self.cross={}
        for stage,s in [(0,self.a),(1,self.a),(2,self.b),(3,self.b)]:
            self.cross[stage]=sum(1<<i for i in range(s,n) if colors[i]!=colors[i-s])
    def transcript(self,u):
        z=(u+self.g)&self.mask
        v=[x^(x>>self.a) for x in [u,z]]
        y=[(x*self.k)&self.mask for x in v]
        w=[x^(x>>self.b) for x in y]
        edges=tuple(x&self.cross[i] for i,x in enumerate([u,z,*y]))
        carries=tuple(tuple(x for x in (((u&mask(p))+(self.g&mask(p)))>>p,
                *((self.k*(x&mask(p)))>>p for x in v),*((self.j*(x&mask(p)))>>p for x in w)))
                for p,_,_ in self.parts)
        return edges,carries
    def local(self,u,side,trans):
        edges,C=trans;owner=self.cm[side]
        def shift(x,idx,s):
            if (x^edges[idx])&owner&self.cross[idx]:raise ValueError
            return (x^((x|(edges[idx]&~owner))>>s))&owner
        def calc(x,i,k,add):
            res=0
            for z,(p,d,c) in enumerate(self.parts):
                if c!=side:continue
                v=((x>>p)&mask(d))*k+((add>>p)&mask(d))+C[z][i]
                if z+1<len(C) and C[z+1][i]!=(v>>d):raise ValueError
                res|=(v&mask(d))<<p
            return res
        try:
            u&=owner; z=calc(u,0,1,self.g)
            v=[shift(x,i,self.a) for i,x in enumerate((u,z))]
            y=[calc(x,1+i,self.k,0) for i,x in enumerate(v)]
            w=[shift(x,2+i,self.b) for i,x in enumerate(y)]
            return tuple(calc(x,3+i,self.j,0) for i,x in enumerate(w))
        except ValueError:return None
def scatter(x,inds):
    return sum((x>>j&1)<<i for j,i in enumerate(inds))
def check(n,k,period,all_trans=False):
    # For finite verification deliberately use a nondegenerate coloring.
    colors=[int(i%period>=period//2) for i in range(n)]
    s=Stripes(n,colors,0 if all_trans else G,1 if all_trans else K1,1 if all_trans else K2)
    free=[i for i in range(n) if colors[i]==0][:k//2]+[i for i in range(n) if colors[i]==1][:k-k//2]
    base=(0xfedcba9876543210123456789<<2)&s.mask&~sum(1<<i for i in free)
    seeds=[base|scatter(x,free) for x in range(1<<len(free))]
    # Invertible GF(2) halves; explicitly check xorshift action on partial outputs.
    def syn(x,y):return x^(x>>2)^y^((y<<3)&s.mask)
    def brute(u):return syn(mix(u,n,s.a,s.b,s.k,s.j),mix((u+s.g)&s.mask,n,s.a,s.b,s.k,s.j))
    target=brute(seeds[17%len(seeds)]);expected=sorted(u for u in seeds if brute(u)==target)
    P={s.transcript(u) for u in seeds}
    if all_trans:
        # G=0, multipliers 1 force zero carries. Enumerate all crossing messages independently.
        crossbits=[(j,i) for j,cm in s.cross.items() for i in range(n) if cm>>i&1]
        z=tuple((0,0,0,0,0) for _ in s.parts); P=set()
        for m in range(1<<len(crossbits)):
            msg=[0]*4
            for idx,(j,i) in enumerate(crossbits):msg[j]|=((m>>idx)&1)<<i
            P.add((tuple(msg),z))
    answers=[];accepted=0
    sides=[sorted({u&cm for u in seeds}) for cm in s.cm]
    for trans in P:
        tables=[{} for _ in range(2)]
        for side in range(2):
            for u in sides[side]:
                o=s.local(u,side,trans)
                if o is not None:tables[side].setdefault(syn(*o),[]).append(u)
        for val,A in tables[0].items():
            for l in A:
                for r in tables[1].get(val^target,[]):answers.append(l|r)
        accepted+=sum(map(len,tables[0].values()))*sum(map(len,tables[1].values()))
    assert sorted(answers)==expected and accepted==len(seeds)
    return dict(n=n,free=k,transcripts=len(P),all_boundary_assignments=all_trans,joined=accepted,solutions=len(answers))
if __name__=='__main__':
    data=[check(n,8,6) for n in [*range(12,25),28,64,129,257]]
    data.append(check(12,4,20,True))
    print(json.dumps(data,indent=2))
