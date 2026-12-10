"""Reconstruct u from a+b+c low bits on three wires; inspect the dense matrix complements."""
import json,random
from model import G,K1,K2,parameters,pair,pivots,dense

def extend(low,have,v,length,shift):
    # Know low 'have' bits of z and 'length' low bits of z XOR (z >> shift).
    z=low
    for j in range(length):
        i=j+shift
        if i>=have:z|=(((v>>j)^(z>>j))&1)<<i
    return z

def reconstruct(n,u_low,y_low,x_low,right=False):
    m,a,b=parameters(n);c=n-a-b
    v0=y_low*pow(K1,-1,1<<b)&((1<<b)-1)
    base=extend(u_low,a,v0,b,a)
    if right:
        base=(base+G)&((1<<(a+b))-1)
        y_low=((base^(base>>a))*K1)&((1<<b)-1)
    w=x_low*pow(K2,-1,1<<c)&((1<<c)-1)
    y=extend(y_low,b,w,c,b)
    v=y*pow(K1,-1,1<<(b+c))&((1<<(b+c))-1)
    word=extend(base,a+b,v,b+c,a)
    return (word-(G if right else 0))&m

def run():
    rng=random.Random(144797);out=[]
    for n in (12,16,20,24,28,64):
        m,a,b=parameters(n);c=n-a-b
        us=range(1<<n) if n<=16 else [rng.getrandbits(n) for _ in range(16384)]
        for u in us:
            y,_,_,_,x,h=pair(u,n)
            for right,last in ((False,x),(True,h)):
                assert reconstruct(n,u&((1<<a)-1),y&((1<<b)-1),last&((1<<c)-1),right)==u
        rows,_=dense(n,0);ranks=[]
        for p in range(n+1):
            hidden=(m^((1<<p)-1));ranks.append(len(pivots([r&(hidden|hidden<<n) for r in rows])))
        out.append(dict(n=n,samples=len(us),a=a,b=b,c=c,hidden_ranks=ranks))
    print(json.dumps(out,indent=1))
if __name__=='__main__':run()
