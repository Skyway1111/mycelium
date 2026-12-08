from common import *
from collections import Counter
import math

class Net:
    def __init__(self,n):
        self.n=n
        self.gates=[('C',0,0),('C',1,1)]+[('I',i,i) for i in range(n)]
        self.cache={}
    def gate(self,op,a,b):
        if a>b: a,b=b,a
        if op=='X':
            if not a: return b
            if a==b: return 0
        if op=='A':
            if not a: return 0
            if a==1 or a==b: return b
        k=(op,a,b)
        if k not in self.cache:
            self.cache[k]=len(self.gates)
            self.gates.append(k)
        return self.cache[k]
    def xor(self,a,b): return self.gate('X',a,b)
    def prod(self,a,b): return self.gate('A',a,b)
    def reduce(self,op,x):
        x=list(x)
        while len(x)>1:
            x=[op(x[j],x[j+1]) for j in range(0,len(x)-1,2)]+(x[-1:] if len(x)%2 else [])
        return x[0]
    def add(self,x,y):
        # Inclusive prefix (G,P) with disjoint generate and propagated-generate.
        p=[self.xor(a,b) for a,b in zip(x,y)]
        g=[self.prod(a,b) for a,b in zip(x,y)]
        out=p.copy(); h=1
        while h<len(x):
            oldg,oldp=g.copy(),p.copy()
            for i in range(h,len(x)):
                g[i]=self.xor(oldg[i],self.prod(oldp[i],oldg[i-h]))
                p[i]=self.prod(oldp[i],oldp[i-h])
            h*=2
        return [self.xor(v,w) for v,w in zip(out,[0]+g)]
    def mul(self,x,k):
        cols=[[x[i-j] for j in range(i+1) if k>>j&1] for i in range(len(x))]
        while any(len(v)>2 for v in cols):
            nxt=[[] for _ in cols]
            for i,v in enumerate(cols):
                z=3*(len(v)//3)
                nxt[i].extend(v[z:])
                for j in range(0,z,3):
                    a,b,c=v[j:j+3]; t=self.xor(a,b)
                    nxt[i].append(self.xor(t,c))
                    if i+1<len(x):
                        nxt[i+1].append(self.xor(self.prod(a,b),self.prod(c,t)))
            cols=nxt
        xy=[(v+[0,0])[:2] for v in cols]
        return self.add(*zip(*xy))
    def mix(self,x,m):
        for d,k in [(m.a,K1),(m.b,K2)]:
            x=[self.xor(a,b) for a,b in zip(x,x[d:]+[0]*d)]
            x=self.mul(x,k)
        return x
    def info(self,root):
        live=set(); stack=[root]
        while stack:
            i=stack.pop()
            if i in live: continue
            live.add(i)
            op,a,b=self.gates[i]
            if op in 'AX': stack.extend([a,b])
        count=Counter(); depth={}; degree={}
        for i in sorted(live):
            op,a,b=self.gates[i]; count[op]+=1
            depth[i]=1+max(depth[a],depth[b]) if op in 'AX' else 0
            degree[i]=min(self.n,degree[a]+degree[b]) if op=='A' else max(degree[a],degree[b]) if op=='X' else int(op=='I')
        return dict(gates=dict(count),depth=depth[root],formal_degree_capped=degree[root])

def run(n):
    m=Mixer(n); net=Net(n); x=list(range(2,2+n))
    left=net.mix(x,m); right=net.mix(net.add(x,[(G>>i)&1 for i in range(n)]),m)
    rs=rows(n)
    parities=[net.reduce(net.xor,[w for j,w in enumerate(left+right) if ((l|(r<<n))>>j)&1]) for l,r in rs]
    rng=random.Random(BASE+n); seeds=np.array([rng.getrandbits(n) for _ in range(64)],dtype=U)
    ref=syndrome(m,seeds,rs)
    outputs={}
    for c in sorted({1,4,8,12,16,n}):
        if c>n: continue
        target=int(ref[0]) & ((1<<c)-1)
        root=net.reduce(net.prod,[(p if target>>i&1 else net.xor(1,p)) for i,p in enumerate(parities[:c])])
        val=[]
        for op,a,b in net.gates:
            val.append(((1<<64)-1 if a else 0) if op=='C' else
                       sum(((int(z)>>a)&1)<<j for j,z in enumerate(seeds)) if op=='I' else
                       val[a]^val[b] if op=='X' else val[a]&val[b])
        assert val[root]==sum(int((int(s)&((1<<c)-1))==target)<<j for j,s in enumerate(ref))
        outputs[c]=net.info(root)
    return outputs

if __name__=='__main__':
    save('circuit',{n:run(n) for n in (12,16,20,64)})

