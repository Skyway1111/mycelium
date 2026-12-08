"""Independent algebraic and consistency checks on the delivered evidence."""
from design import *
from collections import Counter
def check_words(rows,n,path):
    mask=(1<<n)-1
    gen=systematic(rows,n,0)
    tabs=[]
    for i in range(0,n,8):
        t=[0]
        for v in gen[i:i+8]:t+=[w^v for w in t]
        tabs.append(t)
    count=Counter();seen=set()
    for h,l in map(str.split,path.read_text().splitlines()):
        w=int(l,16)|(int(h,16)<<n);z=0;x=w&mask
        for t in tabs:z^=t[x&(len(t)-1)];x>>=8
        assert z==w and w not in seen
        seen.add(w);count[w.bit_count()]+=1
    return count
main=make(64)[0];c=check_words(main,64,ROOT/'exact21.txt')
assert c=={15:1,16:9,17:35,18:200,19:1128,20:6525,21:33011}
for p in sorted((ROOT/'samples').glob('*/input.json')):
    s=json.loads(p.read_text());perm=s['permutation']
    g=[sum(((int(w,16)>>j)&1)<<i for i,j in enumerate(perm)) for w in s['rows']]
    check_words(g,64,p.parent/'exact17.txt')
light=list(map(lambda w:int(w,16),json.loads((ROOT/'light_basis64.json').read_text())))
assert len(basis(light))==64 and max(w.bit_count() for w in light)==18
for n in (12,16,20,24,64):
    rows,u=make(n);levels=echelon_hulls(rows,n)
    assert [(d,len(q)) for d,q in levels]==[(n,n)]
    for k in KS:
        q=families(n,k)['lowH'];assert [w>>n for w in q]==[1<<i for i in range(k)]
    if n<64:
        data=(ROOT/f'verify{n}.txt').read_text().splitlines()
        for i in range(0,len(data),3):
            a,b,c=[r.split() for r in data[i:i+3]]
            assert a[4]==b[4]==c[4]==str(1<<n) and b[5]=='0' and a[6:9]==b[6:9]==c[6:9]
for n in (12,16):
    for k,s,h in map(str.split,(ROOT/f'toy_support{n}.txt').read_text().splitlines()):
        assert int(h,16).bit_count()==int(s) and len(short(make(n)[0],int(h,16)))>=int(k)
for k,v in json.loads((ROOT/'geometry.json').read_text())['windows'].items():
    s,h,rows=v['support_witness']
    assert s==int(h,16).bit_count() and len(basis(map(lambda x:int(x,16),rows)))==int(k) and len(short(main,int(h,16)))>=int(k)
js=json.loads((ROOT/'fibers.json').read_text())
f=next(x for x in js if x['n']==64 and x['k']==10)
assert sum(int(k)*v for k,v in f['solutions'].items())==260 and sum(f['solutions'].values())==256
print('Passed certified list membership, six independent samples, complete basis, raw-prefix ranks, coset normalization, toy all-seed sets, support witnesses and fiber totals.')
