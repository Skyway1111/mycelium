from functools import reduce
import json,random,subprocess,tempfile
from stripes import K1,K2,G,mix
def run(n,h,k,mode):
    rng=random.Random(n+30*h);m=(1<<n)-1;a=(30*n+32)//64;b=(27*n+32)//64
    def basis():
        columns=[1<<i for i in range(n)]
        for _ in range(10*n):
            i,j=rng.sample(range(n),2);columns[i]^=columns[j]
        return columns
    l,r=basis(),basis()
    def table(cols):
        return [
            [reduce(int.__xor__,(cols[j+i] for i in range(min(8,n-j)) if x>>i&1),0)
             for x in range(256)] for j in range(0,n,8)]
    lt,rt=table(l),table(r)
    def mat(x,T):
        z=0
        for row in T:z^=row[x&255];x>>=8
        return z
    def f(u):return mix(u,n,a,b,K1,K2)
    def syn(u):return mat(f(u),lt)^mat(f((u+G)&m),rt)
    def inverse(x):
        out=x
        for j in range(a,n,a):out^=x>>j
        return out
    start=0 if k==n-h else (rng.randrange(1<<(n-h-k))<<k)
    if mode=='paired':
        top=inverse(1<<(n-1));words=[v^d for v in range(start,start+(1<<k)) for d in (0,top)]
    else:words=[inverse(v|(q<<(n-h))) for v in range(start,start+(1<<k)) for q in range(1<<h)]
    target=syn(words[len(words)//3]);expected=sorted(u for u in words if syn(u)==target)
    with tempfile.NamedTemporaryFile(mode='w',dir='.',suffix='.columns') as f1:
        f1.write(''.join(f'{a:x} {b:x}\n' for a,b in zip(l,r)));f1.flush()
        cmd=['./solve',str(n),str(h),f1.name,f'{target:x}',f'{start:x}',str(k)]
        for op in ('list','count'):
            p=subprocess.run(cmd+[op,mode],capture_output=True,text=True,check=True)
            assert int(p.stderr)==len(expected)
            assert sorted(map(lambda x:int(x,16),p.stdout.split()))==(expected if op=='list' else [])
        if k==n-h:
            out=subprocess.check_output(['./gray',str(n),f1.name,f'{target:x}','0',str(n)],text=True)
            assert sorted(int(s,16) for s in out.split())==expected
    return dict(n=n,h=h,mode=mode,seeds=len(words),hits=len(expected))
if __name__=='__main__':
    data=[run(n,2,min(n-2,14),'indexed') for n in range(12,25)]+[run(64,5,10,'indexed'),run(64,1,14,'paired')]
    print(json.dumps(data,indent=2))
