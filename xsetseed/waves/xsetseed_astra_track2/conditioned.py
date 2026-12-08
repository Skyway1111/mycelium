"""Exact integer count and unbiased seed sampler given a round-one modular difference."""
import collections, functools, json, random
from model import G, K1, dense, pair, parameters, pivots, project

def choice_weighted(rng, items):
    total=sum(x[-1] for x in items)
    i=rng.randrange(total)
    for x in items:
        i-=x[-1]
        if i<0: return x[:-1]
    raise AssertionError

class Conditional:
    def __init__(self,n,delta):
        self.n=n
        mask,self.a,_=parameters(n)
        self.r=n-2*self.a
        self.D=delta*pow(K1,-1,1<<n)&mask
        roots=[]
        for end in range(16):
            for digits, start in self.initial(end):
                count=self.suffix(self.r,start,end)
                if count: roots.append((end,start,digits,count))
        self.roots=roots
        self.mass=sum(x[-1] for x in roots)

    def initial(self,end):
        a,r,D=self.a,self.r,self.D
        m=(1<<r)-1
        for q in range(1<<(3*r)):
            l,v,t=q&m,q>>r&m,q>>(2*r)
            h0=l+(G&m)
            h1=v+(G>>a&m)+(end&1)
            h2=t+(G>>(2*a)&m)+(end>>1&1)
            z0=(l^v)+(D&m)
            z1=(v^t)+(D>>a&m)+(end>>2&1)
            z2=t+(D>>(2*a)&m)+(end>>3&1)
            if ((z0^h0^h1)|(z1^h1^h2)|(z2^h2))&m: continue
            s=(h0>>r)|((h1>>r)<<1)|((z0>>r)<<2)|((z1>>r)<<3)
            yield l|(v<<a)|(t<<(2*a)),s

    @functools.lru_cache(None)
    def transitions(self,j,s):
        a,D=self.a,self.D
        opts=[]
        for raw in range(4):
            l,v=raw&1,raw>>1
            h0=l+(G>>j&1)+(s&1)
            h1=v+(G>>(a+j)&1)+(s>>1&1)
            z0=(l^v)+(D>>j&1)+(s>>2&1)
            z1=v+(D>>(a+j)&1)+(s>>3&1)
            if ((z0^h0^h1)|(z1^h1))&1: continue
            dest=h0>>1|(h1>>1)<<1|(z0>>1)<<2|(z1>>1)<<3
            opts.append((l<<j|v<<(a+j),dest))
        return opts

    @functools.lru_cache(None)
    def suffix(self,j,s,end):
        if j==self.a: return int(s==end)
        return sum(self.suffix(j+1,v,end) for _,v in self.transitions(j,s))

    def draw(self,rng):
        end,s,seed=choice_weighted(rng,self.roots)
        for j in range(self.r,self.a):
            digit,s=choice_weighted(rng,[(d,v,self.suffix(j+1,v,end)) for d,v in self.transitions(j,s)])
            seed |=digit
        return seed

def run():
    rng=random.Random(407521)
    out=[]
    for n in (12,16,20,24,64):
        mask,a,b=parameters(n); rows,_=dense(n,1)
        for trial in range(6):
            base=rng.getrandbits(n)
            yl,yh,*_=pair(base,n);delta=(yh-yl)&mask
            bucket=Conditional(n,delta)
            if n<=16:
                assert sum((lambda y:(y[1]-y[0])&mask)(pair(u,n))==delta for u in range(1<<n))==bucket.mass
            samples=[bucket.draw(rng) for _ in range(384)]
            vals=[]; errors=[]; diffs=[]; projections=[]; xor_outputs=[]
            for u in samples:
                yl,yh,wl,wh,xl,xh=pair(u,n)
                assert (yh-yl)&mask==delta
                vals.append(xl|(xh<<n))
                errors.append((wh-yh)-(wl-yl))
                diffs.append((wh-wl)&mask)
                projections.append(project(vals[-1],rows))
                xor_outputs.append(xl^xh)
            def affine(v):return len(pivots([x^v[0] for x in v]))
            out.append(dict(n=n,trial=trial,delta=hex(delta),mass=bucket.mass,
                            sample_count=len(samples),unique_seeds=len(set(samples)),pair_rank=affine(vals),
                            syndrome_rank=affine(projections),diff_rank=affine(diffs),
                            distinct_d2=len(set(errors)),d2_range=[min(errors),max(errors)],
                            xor_output_rank=affine(xor_outputs)))
    print(json.dumps(out,indent=1))

if __name__=='__main__':run()
