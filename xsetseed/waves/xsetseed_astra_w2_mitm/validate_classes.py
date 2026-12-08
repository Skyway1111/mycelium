from common import *
from fractions import Fraction
import subprocess,sys,math
def run():
    out=[];checks=[];inp=[]
    for n in list(range(12,25))+[64]:
        cuts=range((n+1)//2-1,n-(27*n+32)//64+1)
        for k in cuts:
            s=json.loads(subprocess.check_output([ROOT/'classes',str(n),str(k)]))
            c=INST[n]['B_columns'];H=[1<<i for i in range(k,n)]+c[k:]
            r=n-len(span(H));delta=2*(n-k)-len(span(H))
            U=sum(s['hist']);checksmax=sum(w*min(max(0,i-1),1<<delta) for i,w in enumerate(s['hist']))
            s.update(groups=U,r=r,delta=delta,worst_extra_checks=checksmax,mean_extra_checks=str(Fraction(checksmax,1<<r)),
                universal_mean_extra_checks=str(Fraction((1<<n)-U,1<<max(0,2*k-n))))
            s['log_groups']=math.log2(U)
            out.append(s);dump('classes.jsonl',out)
        if n==64:continue
        rng=random.Random(54897+n);L0=[1<<i for i in range(n)]
        def rndsing():
            while True:
                A=[rng.getrandbits(n) for _ in range(n-1)];B=[rng.getrandbits(n) for _ in range(n-1)]
                if len(span(A))==len(span(B))==n-1 and len(span(A+B))==n:break
            return A+[apply(A,rng.getrandbits(n-1))],B+[apply(B,rng.getrandbits(n-1))]
        mats=[('normalized',L0,INST[n]['B_columns']),('both_singular',*rndsing()),('identity_pair',L0,L0)]
        for kind,L,R in mats:
            for k in sorted({(n+1)//2,(n+1)//2+1}):
                seed=INST[n]['offset_seed']
                inp.append(' '.join(map(str,[n,k,seed,*L,*R])));checks.append(dict(matrix=kind,n=n,k=k,L=L,R=R,seed=seed))
    (ROOT/'class_checks.in').write_text('\n'.join(inp)+'\n')
    cmd=subprocess.run([ROOT/'classes'],input='\n'.join(inp)+'\n',text=True,capture_output=True,check=True)
    for c,line in zip(checks,cmd.stdout.splitlines(),strict=True):
        c.update(json.loads(line));s=next(i for i in out if (i['n'],i['k'])==(c['n'],c['k']))
        assert c['groups']==s['groups']
    dump('class_checks.jsonl',checks)
if __name__=='__main__':run()
