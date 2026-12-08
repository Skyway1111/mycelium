"""Exact local stride relations and certified shortest vectors for the native mixer."""
import csv
import json
import sys
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import isqrt, prod
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'xsetseed_astra_w3_lll'))
from lattice import certificate, det, dot, gs, lll
sys.path.insert(0, str(HERE.parent / 'xsetseed_astra_w4_setjoin'))
from directions import probes

N = 1 << 64
G = 0x9e3779b97f4a7c15
K1 = 0xbf58476d1ce4e5b9
K2 = 0x94d049bb133111eb
I = pow(K1, -1, N)
J = pow(K2, -1, N)


@cache
def site(s, t, states, v, w):
    """Determinize both raw carry tracks under the observed XOR pair."""
    nxt = 0
    for c in range(4):
        if states >> c & 1:
            for x in (0, 1):
                y = x ^ v
                a, b = x + s + (c & 1), y + t + (c >> 1)
                if (a ^ b) & 1 == w:
                    nxt |= 1 << ((a >> 1) + 2 * (b >> 1))
    return nxt


def edgecount(L, s, t, initial):
    count = {initial: 1}
    for h in range(L):
        new = {}
        for state, mass in count.items():
            for v, w in product(range(2), repeat=2):
                nxt = site(s >> h & 1, t >> h & 1, state, v, w)
                if nxt:
                    new[nxt] = new.get(nxt, 0) + mass
        count = new
    return sum(count.values())


def brute_edges(L, s, t, initial):
    mask = (1 << L) - 1
    return {(x ^ y, ((x+s+(c & 1)) ^ (y+t+(c >> 1))) & mask)
            for x in range(mask+1) for y in range(mask+1)
            for c in range(4) if initial >> c & 1}


def native_window(h, L):
    mask = (1 << L) - 1
    gap = (G >> (h+L)) & ((1 << (30-L)) - 1)
    # Any carry leaving X admits both carries entering Y, by setting the gap to 0 or all ones.
    assert 0 < gap < (1 << (30-L))-1
    return (G >> h) & mask, (G >> (30+h)) & mask, 5 if h == 0 else 15


def windows():
    rows = []
    for L in range(4, 17):
        for h in range(35-L):
            s,t,inc = native_window(h,L)
            e = edgecount(L,s,t,inc)
            if L <= 7:
                assert e == len(brute_edges(L,s,t,inc))
            rows.append((h,L,s,t,inc,e,4**L,str(Q(e,4**L)),str(Q(e,1<<L)),
                         e << (64-2*L), (4**L+7)//8))
    with (HERE/'windows.csv').open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['offset','width','s','t','carry_subset','physical_edges','ambient_cells',
                      'pass_fraction','left_posts_per_word_by_right_key','mean_full_leaf_proposals','bitmap_bytes'])
        out.writerows(rows)
    return rows


def shortest(basis):
    """Fincke–Pohst over exact Gram–Schmidt data, including every tie up to sign."""
    mu, norms = gs(basis)
    size = len(basis)
    radius = min(dot(v,v) for v in basis)
    found = set()
    nodes = 0
    coeff = [0]*size
    def visit(j, spent):
        nonlocal radius, nodes
        nodes += 1
        if j < 0:
            if not any(coeff):
                return
            vector = tuple(sum(coeff[i]*basis[i][d] for i in range(size)) for d in range(size))
            n2 = dot(vector,vector)
            assert n2 == spent
            if n2 < radius:
                radius = n2
                found.clear()
            sign = next(x for x in vector if x)
            found.add(vector if sign>0 else tuple(-x for x in vector))
            return
        center = -sum((Q(coeff[i])*mu[i][j] for i in range(j+1,size)),Q())
        remaining = (radius-spent)/norms[j]
        den = center.denominator
        reach = isqrt((remaining*den*den).__floor__())
        lo = -((reach-center.numerator)//den)
        hi = (center.numerator+reach)//den
        for v in sorted(range(lo,hi+1),key=lambda z:abs(z-center)):
            now = spent+(v-center)**2*norms[j]
            if now <= radius:
                coeff[j]=v
                visit(j-1,now)
        coeff[j]=0
    visit(size-1,Q())
    assert found
    return {'squared_length':radius,'shortest':sorted(found),'enumeration_nodes':nodes}


def geometry():
    out = {'constants':{k:hex(v) for k,v in dict(G=G,K1=K1,K2=K2,I=I,J=J,IJ=I*J%N).items()},
           'joint_word_lsb_first':[[G>>i&1,G>>(30+i)&1] for i in range(34)],'scalar':{},'cuts':[]}
    for name, val in [('I',I),('J',J),('IJ',(I*J)%N)]:
        out['scalar'][name] = {}
        for p in sorted({27,54,64,*range(50,59)}):
            m=1<<p
            basis=lll([[1,val%m],[0,m]])
            assert abs(det(basis))==m
            info=shortest(basis)
            assert all((q*val-r)%m==0 for q,r in info['shortest'])
            out['scalar'][name][p] = dict(covolume=m,**info)
    with (HERE/'palette.txt').open('w') as f:
        for k in range(6,15):
            c=certificate(64,k,True)
            basis=[[x*w for x,w in zip(r,c['weights'])] for r in c['basis']]
            info=shortest(basis)
            m=c['modulus']
            qs=list(probes(64,k))
            bins=[m//min(m,1<<((max(1,r)-1).bit_length())) for r in c['radii']]
            (s1,_),(s2,low_width)=c['window']
            skip=k-low_width
            centered=lambda z: (z+m//2)%m-m//2
            floor_width=[]
            for axis,q in enumerate(qs):
                u,v=centered(q*I*(1<<s1)),centered(q*I*(1<<s2))
                width=0
                for j in range(k):
                    a=u*(1<<j);b=v*(1<<(j-skip)) if j>=skip else 0
                    opts=(a+b,a-b)
                    width+=min(abs(centered(z) if axis>=3 else z) for z in opts)
                floor_width.append(2*(width+q*c['weights'][0]))
            if k>=11:assert min(floor_width)>=m-1
            c.update(weighted_covolume=abs(det(basis)),normalized_covolume=str(Q(prod(c['weights']),m)),
                     exact_SVP=info,shortest_unscaled=[[x//w for x,w in zip(v,c['weights'])] for v in info['shortest']],
                     axis_palette=qs,bins=bins,neighbors=prod(min(3,b) for b in bins),
                     minimum_pair_widths=floor_width,always_saturated=sum(x>=m-1 for x in floor_width),
                     mean_unary_postings=2*m,lookup_count=m*prod(min(3,b) for b in bins))
            print(k,*qs,file=f)
            out['cuts'].append(c)
    (HERE/'geometry.json').write_text(json.dumps(out,indent=1)+'\n')
    return out


if __name__=='__main__':
    rows=windows()
    data=geometry()
    print('windows',len(rows),'cuts',len(data['cuts']),'scalar lattices',sum(map(len,data['scalar'].values())))
