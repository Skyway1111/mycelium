"""Rectangle incidence dictionaries for stars, arbitrary tables, and two oriented marker groups."""
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from math import comb
from markers import best_marker, rows
from midpoint import cap_factor,normalization,shear,constant_neighbors


def subsets(d, k):
    for pos in combinations(range(d), k):
        yield sum(1 << i for i in pos)


def selectors(d, threshold, picks):
    if not 1 <= picks <= threshold <= d:
        raise ValueError('need 1 <= picks <= threshold <= number of blocks per group')
    remaining = set(subsets(d, threshold))
    options = list(subsets(d, picks))
    chosen = []
    while remaining:
        best = max(options, key=lambda s: sum(z & s == s for z in remaining))
        remaining = {z for z in remaining if z & best != best}
        chosen.append(best)
        options.remove(best)
    return chosen


def membership(rectangles, size):
    keys = [[[] for _ in range(size)] for _ in range(2)]
    for label, (left, right) in enumerate(rectangles):
        for side, group in enumerate((left, right)):
            for x in group:
                keys[side][x].append(label)
    return keys


def moments(keys):
    size = len(keys[0])
    left, right = [], []
    for table, counts in zip(keys, (left, right)):
        for labels in table:
            for key in labels:
                if key >= len(counts):
                    counts.extend([0]*(1+key-len(counts)))
                counts[key] += 1
    return (Fraction(sum(left),size), Fraction(sum(right),size),
            Fraction(sum(x*y for x,y in zip(left,right)),size*size))


@cache
def stars(L,s,t):
    size=1<<L
    try:
        if L<2:raise ValueError
        left,right,active=normalization(s,t,L)
    except ValueError:
        return [[[x] for x in range(size)],
                [[i for i in range(size) if edges>>i&1] for edges in rows(L,s,t)]]
    return [[[x] for x in range(size)],
            [sorted(x^left for x in constant_neighbors(shear(y^right,L,active),L))
             for y in range(size)]]


def factor(stride, shift, spec):
    kind = spec['kind']
    spans = [tuple(item) for item in spec['blocks']]
    if any(h<0 or L<1 for h,L in spans) or not spans:
        raise ValueError('a factor needs nonempty positive-width blocks')
    params = [(L,(stride>>h)% (1<<L),(stride>>(shift+h))%(1<<L)) for h,L in spans]
    width = sum(L for L,_,_ in params)
    if kind == 'midpoint':
        return spans,cap_factor(params,spec['threshold'])
    if kind == 'table':
        if len(spans)!=1: raise ValueError('explicit table expects one block')
        size = 1<<width
        rects = [(set(a),set(b)) for a,b in spec['rectangles']]
        if any(not (a and b and all(0<=x<size for x in a|b)) for a,b in rects):
            raise ValueError('invalid rectangle')
        keys = membership(rects,size)
        relation = rows(*params[0])
        for x, edges in enumerate(relation):
            covered = 0
            for j in keys[0][x]:
                covered |= sum(1<<v for v in rects[j][1])
            if edges & ~covered: raise ValueError('incomplete rectangle cover')
        return spans,keys
    if kind == 'stars':
        if len(spans)!=1: raise ValueError('stars expect one block')
        keys=stars(*params[0])
        return spans,keys[::-1] if spec.get('reverse') else keys
    if kind=='first':
        marks=[best_marker(*param) for param in params]
        left=[];right=[]
        for raw in range(1<<width):
            owner=0;compatible=[0];off=0
            for i,((L,_,_),(word,neighbors)) in enumerate(zip(params,marks)):
                v=(raw>>off)% (1<<L);off+=L
                for color in (0,1):
                    x=v^(color<<(L-1));label=1+2*i+color
                    if not owner and x==word:owner=label
                    if x in neighbors:compatible.append(label)
            left.append([owner]);right.append(compatible)
        return spans,[right,left] if spec.get('reverse') else [left,right]
    if kind != 'markers' or len(spans)%2:
        raise ValueError('markers need two equally large groups')
    d=len(spans)//2
    b=spec['threshold']
    family=selectors(d,b,spec['picks'])
    options=[best_marker(*param) for param in params]
    mode=spec.get('mode','all')
    if mode not in ('all','typical','left-tail','right-tail'):
        raise ValueError('unknown marker mode')
    twin=bool(spec.get('twins'))
    scale=(1<<spec['picks']) if twin else 1
    cap=len(family)*scale
    tables=[[],[]]
    for raw in range(1<<width):
        hits=near=alternate=flags=0; off=0
        for i,((L,_,_),(word,adj)) in enumerate(zip(params,options)):
            value=(raw>>off)% (1<<L); off+=L
            high=1<<(L-1)
            second=twin and value==(word^high)
            hits |= (value==word or second)<<i
            flags |= second<<i
            near |= (value in adj)<<i
            alternate |= (twin and (value^high) in adj)<<i
        for side in (0,1):
            own=(hits>>(side*d))% (1<<d)
            other=(near>>((1-side)*d))% (1<<d)
            typical=own.bit_count()>=b
            labels=[]
            if mode in ('all','typical') and typical:
                index=next(i for i,mask in enumerate(family) if own&mask==mask)
                positions=[j for j in range(d) if family[index]>>j&1]
                bits=sum(((flags>>(j+side*d))&1)<<k for k,j in enumerate(positions))
                canonical=index*scale+bits
                for i,mask in enumerate(family):
                    if not twin:
                        if other&mask!=mask:continue
                        candidates=(0,)
                    else:
                        positions=[j+(1-side)*d for j in range(d) if mask>>j&1]
                        choices=[[b for b,m in enumerate((near,alternate)) if m>>j&1] for j in positions]
                        candidates=(sum(b<<k for k,b in enumerate(choice)) for choice in product(*choices))
                    for bits in candidates:
                        opposite=i*scale+bits
                        labels.append(2+(opposite*cap+canonical if side else canonical*cap+opposite))
            if mode in ('all','left-tail') and (side or not typical):labels.append(0)
            if mode in ('all','right-tail') and (not side or not typical):labels.append(1)
            tables[side].append(sorted(labels))
    return spans,tables


def marker_counts(d, threshold, picks, size, degree, twins=False):
    fam=selectors(d,threshold,picks)
    colors=1+int(twins)
    p,q=Fraction(colors,size),Fraction(degree,size)
    bad=sum(comb(d,j)*p**j*(1-p)**(d-j) for j in range(threshold))
    alpha=(1-bad)*len(fam)*(colors*q)**picks
    beta=(1-bad)**2*q**(2*picks)
    return {'typical':(alpha,alpha,beta),'left-tail':(bad,Fraction(1),bad),
            'right-tail':(Fraction(1),bad,bad),'all':(alpha+1+bad,alpha+1+bad,beta+2*bad)}
