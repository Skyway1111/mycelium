import json,subprocess,tempfile
from stripes import mix,G,K1,K2
m=(1<<64)-1
f=lambda u:mix(u,64,30,27,K1,K2)
def inv(u):
    u=(u*pow(K2,-1,m+1))&m;u=u^(u>>27)^(u>>54)
    u=(u*pow(K1,-1,m+1))&m;return u^(u>>30)^(u>>60)
tau=f((-G)&m)
with tempfile.NamedTemporaryFile('w',dir='.') as t:
    for i in range(64):t.write(f'{1<<i:x} {1<<i:x}\n')
    t.flush();rows=[]
    for start in (0,0x1234567800000000,0xfedcba9876000000):
        answer=[inv(k)-G&m for j in range(start,start+65536) for k in (j^(j>>1),) if f(inv(k)-G&m)==k^tau]
        out=subprocess.check_output(['./gray','64',t.name,f'{tau:x}',f'{start:x}','16'],text=True)
        assert sorted(answer)==sorted(int(x,16) for x in out.split())
        rows.append(dict(start=start,points=65536,solutions=len(answer)))
print(json.dumps(rows))
