"""Whole-word carry partition and geometric joining of each affine middle displacement."""
from collections import defaultdict
from functools import cache, lru_cache
from itertools import product

from primitives import Elim, gray, inverse_mixer, invshift, lin, mix, pos, shifts


def cubes(n,stride):
    """The outgoing top carry distinguishes the two choices of a flipped top bit."""
    stack=[(0,0,0,0)]
    while stack:
        i,carry,base,flips=stack.pop()
        while i<n and (stride>>i)&1==carry:
            i+=1
        if i<n:
            bit=1<<i
            stack.append((i+1,1,base|bit,flips|bit))
            stack.append((i+1,0,base,flips|bit))
        else:
            yield base,flips


def coefficients(n,base,flips):
    a,_ = shifts(n)
    mask=(1<<n)-1
    P=flips^(flips>>a)
    v=base^(base>>a)
    D=(P-2*(v&P))&mask
    terms=[]
    for i in pos(mask^flips):
        edge=(1<<i)^((1<<i)>>a)
        coefficient=(-2*(((v^edge)&P)-(v&P)))&mask
        if coefficient:
            terms.append((i,coefficient))
    return D,terms


def grouped(n,terms):
    mask=(1<<n)-1
    runs=[]
    prev=None
    for i,coefficient in terms:
        if prev is not None and prev[0]+1==i and (prev[1]*2)&mask==coefficient:
            runs[-1]=(runs[-1][0],runs[-1][1]+1)
        else:
            runs.append((coefficient,1))
        prev=(i,coefficient)
    return runs


def rays(n,base,flips):
    D,terms=coefficients(n,base,flips)
    return D,grouped(n,terms)


def carry_histogram(n,stride):
    rows=[[1]+[0]*n,[0]*(n+1)]
    for i in range(n):
        g=(stride>>i)&1
        match,active=rows[g],rows[1-g]
        shifted=[0]+active[:-1]
        rows[g]=[a+b for a,b in zip(match,shifted)]
        rows[1-g]=shifted
    return [a+b for a,b in zip(*rows)]


def stride_bound(n,stride):
    """Integer work charge up to polynomial factors for the two-list/scan policy."""
    a,_=shifts(n)
    ranks=[sum(w for _,w in visible(n,p)) for p in range(n+1)]
    work=0
    for t,count in enumerate(carry_histogram(n,stride)):
        if count:
            h=min(2*t,t+max(0,n-2*a),n-t)
            raw=n-t
            joined=min(max(p+(h+1)//2,n-r+h) for p,r in enumerate(ranks))
            work+=count<<(min(raw,joined))
    return work


def split_labels(terms):
    values=[(0,0)]
    for i,c in terms:
        values += [(v+c,word|(1<<i)) for v,word in values]
    return values


@cache
def visible(n,p):
    _,b=shifts(n)
    hidden=((1<<n)-1)^((1<<p)-1)
    blind=0
    for i in range(0,n,b):
        blind |= hidden>>i
    sites=((1<<n)-1)^blind
    runs=[]
    for i in pos(sites):
        if runs and sum(runs[-1])==i:
            s,w=runs[-1]
            runs[-1]=(s,w+1)
        else:
            runs.append((i,1))
    return tuple(runs)


class Tags:
    def __init__(self,runs):
        self.runs=runs
        self.coord_masks=tuple((1<<w)-1 for _,w in runs)
    def digit(self,x):
        return tuple((x>>s)&mask for (s,_),mask in zip(self.runs,self.coord_masks))
    def rounded(self,x):
        out=[]
        for (s,_),mask in zip(self.runs,self.coord_masks):
            q,r=divmod(x,1<<s)
            twice=2*r
            out.append((q+(twice>1<<s or (twice==1<<s and q%2)))&mask)
        return tuple(out)
    def add(self,a,b):
        return tuple((x+y)&m for x,y,m in zip(a,b,self.coord_masks))
    def palette(self,k1,rays,i):
        errors=list(product(*(range(1-3*i,min(3*i,1-3*i+(1<<w))) if s else (0,) for s,w in self.runs)))
        size=1<<sum(w for _,w in self.runs)
        def sums(at,total):
            if at==len(rays):
                yield total
                return
            c,w=rays[at]
            radius=i*((1<<w)-1)
            for z in range(-radius,radius+1):
                yield from sums(at+1,total+z*c)
        pts=set()
        for value in sums(0,0):
            t=self.rounded(k1*value)
            for e in errors:
                pts.add(self.add(t,e))
            if len(pts)==size:
                break
        return pts


@lru_cache(maxsize=8)
def byte_tables(columns):
    chunks=[]
    for start in range(0,len(columns),8):
        v=[0]
        for x in columns[start:start+8]:
            v += [y^x for y in v]
        chunks.append(v)
    return chunks


def byte_map(columns):
    chunks=byte_tables(tuple(columns))
    def apply(word):
        answer=0
        for row in chunks:
            answer ^= row[word&255]
            word >>= 8
        return answer
    return apply


def section_scan(n,k1,k2,G,left,right,target,base,free,sections):
    """Vectorized raw enumeration of one disjoint short carry cube."""
    (lm,lv),(rm,rv)=sections
    if n>64:
        for _,extra in gray([1<<i for i in pos(free)]):
            u=base|extra
            x,y=mix(u,n,k1,k2),mix(u+G,n,k1,k2)
            if x&lm==lv and y&rm==rv and lin(left,x)^lin(right,y)==target:
                yield u
        return
    import numpy as np
    from shared import domain
    U=np.uint64
    mask=U((1<<n)-1)
    a,b=map(U,shifts(n))
    def half(u,K):
        v=(u^(u>>a))*U(k1)&mask
        x=(v^(v>>b))*U(k2)&mask
        obs=np.zeros_like(x)
        for j,tab in enumerate(byte_tables(tuple(K))):
            obs ^= np.asarray(tab,dtype=U)[(x>>U(8*j))&U(255)]
        return x,obs
    for u in domain(base,free):
        x,l=half(u,left)
        y,h=half((u+U(G))&mask,right)
        good=((l^h)==U(target)) & ((x&U(lm))==U(lv)) & ((y&U(rm))==U(rv))
        yield from map(int,u[good])


def report(n,k1,k2,G,left,right,target,counts,*,sections=((0,0),(0,0)),
           raw=(0,0),force=None):
    """A section entry is a (fixed mask, fixed value) pair. force is a verification control."""
    mask=(1<<n)-1
    k1,k2,G=k1&mask,k2&mask,G&mask
    _,b=shifts(n)
    if b==0:
        if target==0 and all(value==0 for _,value in sections):
            for u in range(1<<n):
                if u&raw[0]==raw[1]:
                    yield u
        return
    inverse=inverse_mixer(n,k1,k2)
    J=pow(k2,-1,1<<n)
    cache={}
    raw_mask,raw_value=raw
    visible_sizes=[sum(w for _,w in visible(n,p)) for p in range(n+1)]

    def lists(p):
        if p in cache:
            return cache[p]
        low=(1<<p)-1
        tags=Tags(visible(n,p))
        high=[(side,i) for side in (0,1) for i in range(p,n)
              if not (sections[side][0]>>i)&1]
        elim=Elim([(left,right)[side][i] for side,i in high])
        embeds=[1<<(i+n*side) for side,i in high]
        result=[]
        for cols,(fixed,value) in zip((left,right),sections):
            obs=byte_map(cols)
            table=[]
            free=low&~fixed
            for _,extra in gray([1<<i for i in pos(free)]):
                x=value|extra
                syndrome,code=elim.reduce(obs(x))
                piece=invshift((J*x)&low,b,n)
                table.append((x,tags.digit(piece),syndrome,code))
            result.append(table)
        cache[p]=tags,elim,embeds,result
        return cache[p]

    for base,flips in cubes(n,G):
        if (base^raw_value)&flips&raw_mask:
            continue
        free=mask&~(flips|raw_mask)
        pinned=base|raw_value
        D,terms=coefficients(n,base,flips)
        groups=grouped(n,terms)
        h=len(terms)
        def cost(p,post):
            return max(p+post,n-visible_sizes[p]+h)
        plans=[]
        for method,post,extra in [('pack',0,8*len(groups)),('half',(h+1)//2,0),('literal',h,0)]:
            p=min(range(n+1),key=lambda p:cost(p,post))
            plans.append((cost(p,post)+extra,method,p))
        if force in ('pack','half','literal'):
            price,method,p=next(v for v in plans if v[1]==force)
        else:
            price,method,p=min(plans,key=lambda v:(v[0],{'literal':0,'half':1,'pack':2}[v[1]]))
        if force=='scan' or (force is None and free.bit_count()<=price):
            counts[0]+=1
            yield from section_scan(n,k1,k2,G,left,right,target,pinned,free,sections)
            continue
        counts[1]+=1
        tags,elim,embeds,(lt,rt)=lists(p)
        tkey,tcode=elim.reduce(target)
        def complete(x,y,code,assignment=0,selected=0,common=None,displacement=0):
            for lift in elim.lifts(code):
                counts[2]+=1
                word=lin(embeds,lift)
                xl=x^(word&mask)
                u=inverse(xl)
                if u&~free!=pinned or u&selected!=assignment:
                    continue
                if common is not None:
                    a,_=shifts(n)
                    if tags.digit(k1*((u^(u>>a))+displacement))!=common:
                        continue
                if mix(u+G,n,k1,k2)==y^(word>>n):
                    yield u

        incoming=list(product(*((0,1) if s else (0,) for s,_ in tags.runs)))
        if method=='half':
            cut=h//2
            selected=sum(1<<i for i,_ in terms)
            def entries(part,sign,offset,records):
                for val,assignment in split_labels(part):
                    d=tags.digit(sign*k1*(val+offset))
                    changes=[tags.add(d,e) for e in incoming]
                    for x,t,syn,code in records:
                        for delta in changes:
                            yield tags.add(t,delta),syn,code,x,val,assignment
            index=defaultdict(list)
            for t,syn,code,x,val,assignment in entries(terms[:cut],1,0,lt):
                index[t,syn].append((code,x,val,assignment))
            for t,syn,code,y,_,other in entries(terms[cut:],-1,D,rt):
                for c0,x,displacement,assignment in index.get((t,syn^tkey),()):
                    yield from complete(x,y,code^c0^tcode,assignment|other,selected,t,displacement)
            continue
        if method=='literal':
            right_index=defaultdict(list)
            for y,t,syn,code in rt:
                right_index[t,syn].append((y,code))
            offsets={D}
            for c,w in groups:
                offsets={(old+c*v)&mask for old in offsets for v in range(1<<w)}
            steps={tags.add(tags.digit(k1*offset),e) for offset in offsets for e in incoming}
            for x,t,syn,code in lt:
                for step in steps:
                    for y,other in right_index.get((tags.add(t,step),syn^tkey),()):
                        yield from complete(x,y,code^other^tcode)
            continue
        shift=tags.digit(k1*D)
        left_tags={tag:tags.add(tag,shift) for _,tag,_,_ in lt}
        occupied=set(left_tags.values()) | {r[1] for r in rt}
        owner={}
        p2=tags.palette(k1,groups,2)
        for c in occupied:
            if c not in owner:
                for d in p2:
                    v=tags.add(c,d)
                    if v in occupied:
                        owner.setdefault(v,c)
        by_center=defaultdict(lambda:defaultdict(list))
        for x,t,syn,code in lt:
            by_center[owner[left_tags[t]]][syn].append((x,code))
        p5=tags.palette(k1,groups,5)
        neighbors={c:[v for d in p5 if (v:=tags.add(c,d)) in by_center]
                   for c in {owner[r[1]] for r in rt}}
        for y,t,syn,code in rt:
            for c in neighbors[owner[t]]:
                for x,other in by_center[c].get(tkey^syn,()):
                    yield from complete(x,y,tcode^code^other)
