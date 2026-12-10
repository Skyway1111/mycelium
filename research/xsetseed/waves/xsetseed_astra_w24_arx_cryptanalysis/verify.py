from collections import Counter
from fractions import Fraction
from pathlib import Path
import csv
import sys
from proofs import G,K1,K2,registers,rank

def independent_graph_rank(n):
    N=1<<n; bs=[bytearray((N+7)//8) for _ in range(3*n)]
    for u in range(N):
        x=u|registers(u,n)[-1]<<n|registers((u+G)%N,n)[-1]<<(2*n)
        while x:
            k=(x&-x).bit_length()-1
            bs[k][u>>3]|=1<<(u&7);x&=x-1
    columns=[int.from_bytes(x,'little') for x in bs]
    def mons():
        yield (1<<N)-1
        yield from columns
        for j,c in enumerate(columns):
            for i in range(j):yield c&columns[i]
    return rank(mons())
def one_round_oracle():
    n=8;N=1<<n; truth=[sum((((v&mask).bit_count()&1)<<v) for v in range(N)) for mask in range(N)]
    for k,expected in [(K1,Fraction(9,16)),(K2,Fraction(3,4))]:
        highest=0
        for beta in range(1,N):
            z=sum((((k*v&beta).bit_count()&1)<<v) for v in range(N))
            for lin in truth:
                val=abs(N-2*(lin^z).bit_count())
                if val<N:highest=max(highest,val)
        assert Fraction(highest,N)==expected
def subspace_oracle():
    # Enumerate every full-rank map with n=2. Equal multiplicities of row bases
    # permit exact comparison to the uniform-rank distribution.
    n=2;N=4;q=[0,1|(2<<n),2|(3<<n),3|(1<<n)]
    for k in (1,2):
        sums=[]
        for a in range(1,N*N):
            for b in (range(1,N*N) if k==2 else (0,)):
                if a==b:continue
                masks=[a,b,a^b] if k==2 else [a]
                sums.append(sum(sum((-1)**((s&x).bit_count()&1) for x in q)**2 for s in masks))
        assert Fraction(sum(sums),len(sums)*N*N)==Fraction((1<<k)-1,N+1)
def paired_words(lines,n,p,tag):
    size=1<<p
    C={(int(l[2]),int(l[3])):Fraction(int(l[4]),int(l[5])) for l in lines if l[0]==tag and int(l[1])==n}
    C[0,0]=1
    for a in range(size):
        for b in range(size):
            if a.bit_length()!=b.bit_length():
                assert C.get((a,b),0)==0
                C[a,b]=0
    assert all(C[a,b]==C[b,a] for a in range(size) for b in range(size))
    counts=[]
    for x in range(size):
        for y in range(size):
            v=sum((-1)**(((a&x)^(b&y)).bit_count()&1)*C[a,b] for a in range(size) for b in range(size))
            count=v*(1<<(n-2*p))
            assert int(count)==count and count>=0
            counts.append(int(count))
    assert all(sum(counts[j*size:j*size+size])==1<<(n-p) for j in range(size))
    return counts,C
def paired_stats(lines):
    counts,C=paired_words(lines,64,3,'lane')
    highest=max((abs(v),a,b) for (a,b),v in C.items() if a or b)
    print('native_pair_max',*highest)
    variation=Fraction(sum(abs(c-(1<<58)) for c in counts),1<<65)
    energy=sum(v*v for mask,v in C.items() if mask!=(0,0))
    print('native_pair_distance',variation,energy)
    print('native_pair_counts',*counts)
    print('native_lowxor_counts',*(sum(counts[8*x+(x^y)] for x in range(8)) for y in range(8)))
def audit(folder):
    data=[l.split() for l in (folder/'results.txt').read_text().splitlines() if l]
    def by(t):return [l for l in data if l[0]==t]
    orders=by('order')
    assert len(orders)==90 and all(int(l[-1])==0 for l in orders)
    assert {tuple(map(int,(l[1],l[2],l[3]))) for l in orders}=={(n,k,b) for n in (12,16,20,24,32,64) for k in (2,3,4) for b in range(5)}
    for n,expected in [(12,662),(16,1177)]:
        assert independent_graph_rank(n)==expected==int(next(l[2] for l in by('graphquad') if int(l[1])==n))
    assert all(l[2]==l[3] for l in by('graphquad') if int(l[1])>=16)
    direct={(int(l[1]),l[2]):(int(l[3]),int(l[4])) for l in by('global')}
    for l in by('heavy-result'):
        n=int(l[1]); key=n,'Q' if int(l[2]) else 'F'
        if key in direct:assert tuple(map(int,l[3:5]))==direct[key]
    assert len([l for l in by('lowwalsh') if int(l[1])==64])==15
    for l in by('nibbleanf'):
        n,mask,degree=map(int,l[1:4])
        if mask&(mask-1)==0 and n<=24:
            assert degree==int(next(z for z in by('degrees') if z[1:3]==[str(n),'F'])[3+mask.bit_length()-1])
    for l in by('rot'):
        if l[-1]!='None':
            exact=next((v for v in by('rotkernel') if v[1:3]==l[1:3]),None)
            if exact:assert l[-1]==exact[-1]
    assert direct[20,'Q'][0]>0
    adjacent=[l for l in by('adjrot') if l[1]=='64']
    assert len(adjacent)==4 and all(l[l.index('best_pair')+1]=='1' for l in adjacent)
    assert next(l for l in by('adj_union') if l[1]=='64')[2]=='2433216'
    assert len(by('lists'))==26 and all(l[-1]=='64,64=64' for l in by('face') if l[1]=='64' and int(l[4])>=7)
    for n,a,b in [(16,8,4),(20,9,6)]:
        counts,_=paired_words(data,n,3,'lanecheck')
        mask=(1<<n)-1
        def f(u):
            y=K1*(u^(u>>a))&mask;return K2*(y^(y>>b))&7
        distribution=Counter(8*f(u)+f((u+G)&mask) for u in range(1<<n))
        assert counts==[distribution[j] for j in range(64)]
    counts,_=paired_words(data,64,3,'lane')
    assert counts==list(map(int,by('native_pair_counts')[0][1:]))
    rows=list(csv.DictReader((folder/'hybrid.csv').open()))
    assert len(rows)==615 and all(int(r['found'])<=int(r['expected']) for r in rows)
    assert all(r['found']==r['expected'] for r in rows if r['status']=='exact')
    print('Cross-checks passed. SAT completed before fallback on',sum(r['status']=='exact' for r in rows),'of',len(rows),'cases.')
if __name__=='__main__':
    one_round_oracle();subspace_oracle()
    if len(sys.argv)==3 and sys.argv[1]=='--paired':paired_stats([l.split() for l in Path(sys.argv[2]).read_text().splitlines() if l])
    elif len(sys.argv)>1:audit(Path(sys.argv[1]))
    else:print('Independent scalar and random-subspace oracles passed.')
