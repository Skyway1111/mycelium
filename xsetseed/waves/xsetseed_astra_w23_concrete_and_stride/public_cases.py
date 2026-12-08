"""Recover signed Minecraft seeds from matrix-file affine sections with an independent forward oracle."""
from pathlib import Path
from random import Random
import csv,subprocess
from structural import HERE,G,K1,K2,I,J,N
M=N-1;SILVER=0x6a09e667f3bcc909

def apply(cols,indices):
    r=0
    while indices:
        low=indices&-indices;r^=cols[low.bit_length()-1];indices-=low
    return r

def insert(piv,x,tag):
    while x:
        h=x.bit_length()-1
        if h not in piv:piv[h]=(x,tag);return True,tag
        a,b=piv[h];x^=a;tag^=b
    return False,tag

def chart(rows,k,gpu=False):
    r=[l|(h<<64)|(b<<128) for l,h,b in rows];piv=[]
    for j in range(128):
        pos=next((u for u in range(len(piv),64) if r[u]>>j&1),None)
        if pos is None:continue
        m=len(piv);r[pos],r[m]=r[m],r[pos];piv.append(j)
        for v in range(64):
            if v!=m and r[v]>>j&1:r[v]^=r[m]
    assert len(piv)==64
    root=sum((z>>128&1)<<j for j,z in zip(piv,r));basis=[]
    for i in sorted(set(range(128))-set(piv)):
        basis.append((1<<i)|sum(((z>>i)&1)<<j for j,z in zip(piv,r)))
    low=(1<<(64-k))-1
    def kernel(shift):
        out=[];p={}
        for i,col in enumerate(basis):
            ok,t=insert(p,(col>>shift)&low,1<<i)
            if not ok:out.append(t)
            if len(out)==k:break
        return out
    h,l=kernel(64),kernel(0);p={};both=[]
    for v in h:insert(p,v,0)
    for v in l:
        ok,tag=insert(p,v,v)
        if not ok:both.append(tag)
    out=[];q={}
    for v in [*both,*h,*l,*(1<<i for i in range(64))]:
        if insert(q,v,0)[0]:out.append(apply(basis,v))
    assert len(out)==64
    return root,(basis if gpu and both else out),len(both)

def mix(u):
    u&=M;y=((u^(u>>30))*K1)&M
    return ((y^(y>>27))*K2)&M

def inv(x):
    z=(x*J)&M;y=z^(z>>27)^(z>>54);v=(y*I)&M
    return v^(v>>30)^(v>>60)

def masks(rng):
    p={};R=[]
    while len(R)<64:
        x=rng.getrandbits(64)
        if insert(p,x,0)[0]:R.append(x)
    return R

def signed(x):return x-N if x>>63 else x

def run(early=False,shuffle=False):
    dest=HERE/'tmp';dest.mkdir(exist_ok=True);rng=Random(230337)
    output='public-shuffle.csv' if shuffle else ('public-early.csv' if early else 'public-cases.csv')
    with (HERE/output).open('w') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow('matrix mode k shared first bits inputs solutions planted first_solution'.split())
        for family in ['invertible','both_singular','shared','left_only','two_solutions']:
            L=masks(rng);H=masks(rng);transform=masks(rng)
            if family=='both_singular':L[0]=L[1]=H[2]=H[3]=0
            if family=='shared':H=L.copy()
            if family=='left_only':H=[0]*64
            coeff=[(apply(L,v),apply(H,v)) for v in transform]
            k=7 if early else 6;bits=2*k+1;plant=rng.getrandbits(64)
            if family in ('shared','two_solutions'):plant|=1<<63
            x=mix(plant);y=mix(plant+G);point=x|(y<<64)
            for mode in ('solve','minecraft'):
                if family=='two_solutions':
                    second=(inv(y^1)-G)&M;delta=x^mix(second);basis=[delta];span={}
                    assert insert(span,delta,0)[0]
                    while len(basis)<64:
                        v=rng.getrandbits(64)
                        if insert(span,v,0)[0]:basis.append(v)
                    # The inverse of the transposed A31 folds the public masks back once.
                    obs=lambda z:(z^(z<<31)^(z<<62))&M if mode=='minecraft' else z
                    coeff=[(obs(r),obs(sum((((r&v).bit_count()&1)<<i) for i,v in enumerate(basis)))) for r in transform]
                raw=(x^(x>>31),y^(y>>31)) if mode=='minecraft' else (x,y)
                rows=[(a,b,((a&raw[0]).bit_count()^(b&raw[1]).bit_count())&1) for a,b in coeff]
                fold=lambda a:((a^(a<<31))&M) if mode=='minecraft' else a
                root,axis,shared=chart([(fold(a),fold(b),v) for a,b,v in rows],k)
                d={}
                for i,w in enumerate(axis):assert insert(d,w,1<<i)[0]
                ok,v=insert(d,root^point,0);assert not ok
                first=(v>>bits)<<bits;mat=dest/'public.matrix';mat.write_text(''.join(f'{a:016x} {b:016x} {z}\n' for a,b,z in rows))
                for aligned in (first,first^(1<<bits)):
                    hit=[];origin=root^apply(axis,aligned)
                    for i in range(1<<bits):
                        pair=origin^apply(axis,i);u=(inv(pair>>64)-G)&M
                        l=mix(u);h=mix(u+G)
                        if (l|(h<<64))!=pair:continue
                        if mode=='minecraft':l^=l>>31;h^=h>>31
                        assert all((((l&a).bit_count()^(h&b).bit_count())&1)==v for a,b,v in rows)
                        hit.append(signed(u^SILVER) if mode=='minecraft' else u)
                    hit.sort()
                    apps=[('native',16,mode),('word',32,mode),('native',16,'delta' if mode=='solve' else 'minecraft-delta')]
                    if early:apps.append(('word',32,'early-'+mode))
                    if shuffle:apps=[('word',16,'shuffle-'+mode)]
                    for app,param,entry in apps:
                        val=subprocess.check_output([str(HERE/app),entry,str(k),str(param),str(mat),str(aligned),str(bits)],text=True)
                        assert sorted(int(a,10 if mode=='minecraft' else 16) for a in val.split())==hit,(family,mode,app)
                    target=signed(plant^SILVER) if mode=='minecraft' else plant
                    assert (target in hit)==(aligned==first)
                    if family=='two_solutions' and aligned==first:
                        assert (signed(second^SILVER) if mode=='minecraft' else second) in hit and len(hit)>=2
                    out.writerow((family,mode,k,shared,aligned,bits,1<<bits,len(hit),int(aligned==first),hit[0] if hit else ''))
if __name__=='__main__':
    import sys
    run('--early' in sys.argv,'--shuffle' in sys.argv)
