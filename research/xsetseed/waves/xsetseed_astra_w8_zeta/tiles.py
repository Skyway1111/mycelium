"""One actual primal offset, independent uniform translates of a fixed swap chart."""
from collections import Counter,defaultdict
from pathlib import Path
from random import Random
import argparse,json,sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'xsetseed_astra_w7_primal'))
from geometry import geometry

NATIVE1=0xbf58476d1ce4e5b9
NATIVE2=0x94d049bb133111eb
G=0x9e3779b97f4a7c15


def sample(k,trials):
    n,b=64,27
    m=1<<(n-k)
    h=min(k,n-2*b)
    c=k-h
    d=(1<<k)-1
    s1=n-k-b
    s2=max(0,n-k-2*b)
    clear=(m-1)&~(d<<s1)&~(((1<<h)-1)<<s2)
    I,J=pow(NATIVE1,-1,1<<64),pow(NATIVE2,-1,1<<64)
    dual,primal,weights,_=geometry(n,k,I)
    radius=[sum(abs(x)*y for x,y in zip(row,weights)) for row in dual]
    rng=Random(10391+k)
    # Distinct pivots make W independent and disjoint from the top-k subspace.
    span=[0]
    for i in range(k):
        v=(rng.getrandbits(n-2*k)<<k) | (1<<i)
        span+= [x^v for x in span]

    def label(raw,high):
        low=(raw*J)%m
        y=low^(low>>b)^(low>>(2*b))
        a1,a2=y>>s1&d,y>>s2&((1<<h)-1)
        full=I*(y&clear)-G*high
        coeff,phases=zip(*(divmod(row[0]*(full%m),m) for row in dual))
        p=[v-sum(t*x for t,x in zip(row,coeff)) for row,v in zip(primal,(full%m,0,0))]
        q,rem=divmod(NATIVE1*(p[0]-full)+(p[1]<<s1)+(p[2]<<s2),m)
        assert rem==0
        cell=tuple(x//max(1,r) for x,r in zip(phases,radius))
        return (q&d,p[1],p[2],a1,a2),cell

    def walk(left,right):
        loads=[0]*(k+1)
        distinct=[0]*(k+1)
        found=set()
        def visit(s,z,ls,rs):
            lo=(1<<s)-1
            hbits=max(0,s-c)
            lo2=(1<<hbits)-1
            loads[s]+=len(ls)+len(rs)
            bins=[defaultdict(list),defaultdict(list)]
            for side,items in enumerate((ls,rs)):
                rems=set()
                for idx,(q,x,y,a,bmask) in items:
                    t=(z+q)&lo
                    # Exact suffix type for signed digits, including carries.
                    rems.add((((z+q)>>s)&(d>>s),(x+((t^a)&lo))>>s,
                              (y+(((t>>c)^bmask)&lo2))>>hbits,a>>s,bmask>>hbits))
                    if s==k:
                        bins[side][x+(t^a),y+((t>>c)^bmask)].append(idx)
                        continue
                    for bit in (0,1):
                        zz=z+(bit<<s)
                        top=(zz+q)&d
                        key=(bit,((x+(top^a))>>s)&1,
                             ((y+((top>>c)^bmask))>>(s-c))&1 if s>=c else 0)
                        bins[side][key].append((idx,(q,x,y,a,bmask)))
                distinct[s]+=len(rems)
            for key in bins[0].keys() & bins[1].keys():
                if s==k:
                    found.update((i,j) for i in bins[0][key] for j in bins[1][key])
                else:
                    visit(s+1,z+(key[0]<<s),bins[0][key],bins[1][key])
        visit(0,0,list(enumerate(left)),list(enumerate(right)))
        for trial in range(min(12,len(left),len(right))):
            i=trial*17%len(left)
            j=trial*31%len(right)
            def point(label,z):
                q,x,y,a,bmask=label
                t=(z+q)&d
                return x+(t^a),y+((t>>c)^bmask)
            assert ((i,j) in found)==any(point(left[i],z)==point(right[j],z) for z in range(d+1))
        return sum(loads),sum(distinct),len(found)
    for t in range(trials):
        sides=[];cells=[];tagged=[]
        for side in (0,1):
            base=rng.getrandbits(64)
            pairs=[label(base^v,side) for v in span]
            tagged.append(pairs)
            sides.append([x for x,_ in pairs])
            cells.append(Counter(key for _,key in pairs))
        load,compressed,z=walk(*sides)
        common=max(cells[0].keys() & cells[1].keys(),key=lambda cell:(cells[0][cell]*cells[1][cell],cell))
        sub=[[item for item,key in pairs if key==common] for pairs in tagged]
        one=(load,compressed,z) if all(len(v)==len(span) for v in sub) else walk(*sub)
        print(json.dumps(dict(k=k,trial=t,cell_counts=[len(v) for v in cells],
                     max_cell=[max(v.values()) for v in cells],
                     distinct_mask=[len({a^(b<<c) for _,_,_,a,b in side}) for side in sides],
                     largest_common=[len(v) for v in sub],cell_trie=one,
                     resident=load,distinct_suffix=compressed,zero_offset_pairs=z)),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--k',nargs='+',type=int,default=[9,10,11])
    parser.add_argument('--trials',type=int,default=4)
    args=parser.parse_args()
    for k in args.k:
        sample(k,args.trials)
