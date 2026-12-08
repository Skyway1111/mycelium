import csv, math, glob, json
from collections import defaultdict
from pathlib import Path

def read(file):
    with open(file) as fp:
        return list(csv.DictReader(fp))
def write(file,rows):
    with open(file,'w') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def ilog(x): return math.log2(x) if x else None

# Invert binomial Chernoff using only integers. This rounds the lower limit down.
def clean_lower(x,n,den):
    if not x:return 0
    M=2**20
    right=M**n*x**x*(n-x)**(n-x)
    fixed=n**n*den
    lo,hi=0,x*M//n+1
    while hi-lo>1:
        a=(lo+hi)//2
        if a**x*(M-a)**(n-x)*fixed<=right:lo=a
        else:hi=a
    return lo
def geom(v):
    return math.exp(sum(math.log(x) for x in v)/len(v)) if min(v)>0 else 0.
def lower(xs,alpha):return geom(xs)*alpha**(1/len(xs))
def rankinfo(filename):
    data=list(map(int,Path(filename).read_text().split()))
    piv={};order=[]
    for a in data[1:]:
        while a:
            j=a.bit_length()-1
            if j not in piv:piv[j]=a;order.append(j);break
            a^=piv[j]
    assert len(order)==64
    return order
def birthdays():
    r=read('birthday64.csv')
    p=rankinfo('matrix64');flag=rankinfo('flag64')
    assert flag==list(range(63,-1,-1))
    bounds={};base={}
    for row in r:
        l,h,t,z,n=[int(row[k]) for k in ['l','h','t','clean','replicates']]
        q=clean_lower(z,n,len(r)*10**15);a=max(l,h)
        lb=((1<<a)*2718281*t*(t-1)*q)//(2*10**6*2**20)
        bounds[l,h]=max(1<<a,lb)
    base[64,64]=2**64
    for name in ('square64.csv','square13.csv','square14.csv'):
        if Path(name).is_file() and (rr:=read(name)):
            k=int(rr[0]['k']);base[k,k]=int(rr[0]['distinct'])
    strata=allfiles('strata')
    full=read('section64.csv')[0]
    anchors={int(full['anchor']):int(full['distinct'])}
    for rr in strata:
        a=int(rr['anchor'])
        assert a not in anchors
        anchors[a]=int(rr['distinct'])
    base[32,32]=2**32+sum(x-1 for x in anchors.values())
    deficit=2**32-int(full['distinct'])
    out=[]
    for l in range(65):
        for h in range(65):
            def project(data):
                return max([1<<max(l,h)]+[(v+(1<<e)-1)>>e for (x,y),v in data.items() if (e:=max(0,x-l)+max(0,y-h))>=0])
            deterministic=project(base);lb=max(deterministic,project(bounds))
            upper=min(2**min(64,l+h),(2**64-deficit)<<(max(l-32,0)+max(h-32,0)))
            r1=sum(i<h for i in p[:l]);r2=sum(i<h for i in flag[:l])
            out.append(dict(l=l,h=h,rows_random=r1,rows_flag=r2,lower_exact=deterministic,lower_confidence=lb,upper_exact=upper))
    write('grid64_bounds.csv',out)
    cut=[a for a in out if a['l']+a['h']==64]
    return min((math.log2(a['lower_confidence']),a['l'],a['h']) for a in cut)
def allfiles(prefix):
    return [r for file in sorted(glob.glob(prefix+'[0-9].csv')) for r in read(file)]
def sections():
    data=allfiles('strata')
    assert len(data)==128
    values=[int(r['distinct'])/int(r['bins']) for r in data]
    def interval(alpha):
        return [lower(values,alpha/2),1-lower([1-v for v in values],alpha/2)]
    return dict(rows=len(values),mean=sum(values)/len(values),min=min(values),max=max(values),CI95=interval(.05),CI15=interval(1e-15))
def partial():
    data=allfiles('slices')
    assert len(data)==48*5*33
    groups=defaultdict(list)
    for r in data:groups[int(r['m']),int(r['b'])].append(r)
    out=[];alpha=1e-15/(len(groups)*3*2)
    for (m,b),rs in sorted(groups.items()):
        d=dict(m=m,b=b,replicates=len(rs),classes=2**m)
        for col in ['physical','visited','survive']:
            obs=[int(r[col])/2**20 for r in rs]
            gap=[(int(r['seeds'])-int(r[col]))/2**20 for r in rs]
            d[col+'_fraction']=sum(obs)/len(rs)
            d[col+'_lower']=lower(obs,alpha)
            d[col+'_upper']=1-lower(gap,alpha)
        out.append(d)
    write('partial64_estimates.csv',out)
def fibers():
    data=allfiles('fibers');by=defaultdict(dict)
    for r in data:by[int(r['seed'])][int(r['left'])]=int(r['fiber'])
    assert len(by)==96 and all(len(v)==65 for v in by.values())
    weights=[1/max(v.values()) for v in by.values()]
    out=[]
    for k in range(65):
        s=[1/v[k] for v in by.values()]
        out.append(dict(l=k,h=64-k,mean_fraction=sum(s)/len(s),lower_fraction=lower(s,1e-15/65)))
    write('fiber64_estimates.csv',out)
    return dict(count=len(weights),maxima_range=[round(1/max(weights)),round(1/min(weights))],
        geometric_mean=geom(weights),mean=sum(weights)/len(weights),lower=lower(weights,1e-15),
        unit_exponent=64+math.log2(lower(weights,1e-15)),
        diagonal_exponent=63+math.log2(lower(weights,1e-15)))
def combined():
    grid=read('grid64_bounds.csv')
    fixed={int(r['l']):float(r['lower_fraction']) for r in read('fiber64_estimates.csv')}
    fixed[32]=max(fixed[32],sections()['CI15'][0])
    for r in grid:
        l,h=int(r['l']),int(r['h'])
        extra=max(int((2**64)*v*(1-1e-12))>>(max(0,i-l)+max(0,64-i-h)) for i,v in fixed.items())
        r['lower_joint_confidence']=max(int(r['lower_confidence']),extra)
    write('grid64_bounds.csv',grid)
    return min((math.log2(int(r['lower_joint_confidence'])),int(r['l']),int(r['h'])) for r in grid if int(r['l'])+int(r['h'])==64)

if __name__=='__main__':
    import sys
    result={}
    for name in sys.argv[1:] or ['birthdays','sections','partial','fibers','combined']:
        result[name]=globals()[name]()
    print(json.dumps(result,indent=2))

