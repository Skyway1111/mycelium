"""64-bit second-round slices projected to 33, 35, 37 and 64 bits per output."""
from contractions import *

def physical(p,yfree):
    n=64;s=27
    _,d,y=inputs(n)
    carry=((y% (1<<s))+(d% (1<<s)))>>s
    fixmask=((1<<p)-1)^((1<<s)-1)
    if yfree is not None:fixmask|=((1<<n)-1)^((1<<yfree)-1)
    def constraint(i):
        return (y>>i)&1 if fixmask>>i&1 else -1
    cur=[1<<(2*carry)]
    layers=[]
    for i in range(p):
        nex={};layer=[]
        for state in cur:
            if i+s<n:
                to=single_next(d>>i&1,d>>(i+s)&1,constraint(i),constraint(i+s),
                               carry if i==s-1 else -1,state)
            else:
                to=[0]*4
                for c in range(4):
                    if state>>c&1:
                        for a in (0,1):
                            if constraint(i) not in (-1,a):continue
                            l=a+(d>>i&1)+(c&1)
                            to[a+2*(l&1)]|=1<<(l>>1)
            layer.append(tuple(nex.setdefault(v,len(nex)) if v else -1 for v in to))
        layers.append(layer)
        cur=list(nex)
    return minimize(layers)


def experiment(p):
    root=p==64
    fixed=0 if root else p-12
    L=physical(p,12 if root else None)
    m=p
    st,l,h=start(64,L,fixed)
    _,a,b=labels(L,fixed,m,st,l,h)
    mask=np.uint64((1<<m)-1)
    if root:
        _,d,y=inputs(64)
        z=np.arange(1<<12,dtype=np.uint64)+np.uint64(y&~4095)
        zh=z+np.uint64(d)
        c=((y% (1<<27))+(d% (1<<27)))>>27
        ok=(((z% (1<<27))+(d% (1<<27)))>>27)==c
        order=np.argsort(a)
        aa=(z^(z>>27))[ok];bb=(zh^(zh>>27))[ok];expected=np.argsort(aa)
        assert np.array_equal(a[order],aa[expected]) and np.array_equal(b[order],bb[expected])
    xl=a*np.uint64(K2)&mask;xh=b*np.uint64(K2)&mask
    rng=random.Random(923759+p)
    rows=[(v% (1<<p),v>>p) for v in independent(rng,2*p,16)]
    syn=np.zeros(len(a),dtype=np.int32)
    for i,(u,v) in enumerate(rows):
        syn|=((bitsign(xl,u)*bitsign(xh,v))<0).astype(np.int32)<<i
    rec=[]
    for r in [4,8,12,16]:
        counts=np.bincount(syn% (1<<r),minlength=1<<r)
        no=np.flatnonzero(counts==0)
        target=int(no[0]) if len(no) else 0
        payload=[m,fixed,st,l,h,r]+[q for row in rows[:r] for q in row]
        for ly in L[fixed:]:payload.extend([len(ly),*(v for row in ly for v in row)])
        proj=child('carry',payload)
        filt=child('filtered',[*payload[:6],target,*payload[6:]])
        assert proj['size']==len(a) and proj['target0']==counts[0] and filt['size']==counts[target]
        rec.append(dict(r=r,zero_target_hits=int(counts[0]),missing_bins=len(no),tests=filt['tests'],target=target,
                        count=int(counts[target]),peak=max(proj['states']),seconds=proj['seconds']))
    return dict(precision=p,low_pair_bits_fixed=fixed,y_free=12 if root else None,words=len(a),unsliced_case_size=count(L),rows=rec)

if __name__=='__main__':
    data=[experiment(p) for p in [33,35,37,64]]
    Path('extensions.json').write_text(json.dumps(data,indent=1)+'\n')
    print([(x['precision'],x['words'],x['rows'][-1]) for x in data])
