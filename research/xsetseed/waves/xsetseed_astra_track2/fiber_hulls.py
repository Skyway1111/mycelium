"""Test direct affine rejection on the exact carry/difference fibers; certify two cube integral ranks."""
import math,collections,json,random
import numpy as np
from model import K1,K2,G,dense,parameters,pivots,project
from fiber import fiber,masks

def make_table(rows):
    out=np.zeros((16,256),dtype=np.uint64)
    for j in range(16):
        for k in range(256):out[j,k]=project(k<<(8*j),rows)
    return out

def words(u):
    def mix(v):
        y=(v^(v>>30))*K1;return (y^(y>>27))*K2
    return mix(u),mix(u+G)

def syndrome(x,y,table):
    v=np.zeros_like(x)
    for j in range(8):
        v^=table[j,(x>>(8*j))&255]^table[8+j,(y>>(8*j))&255]
    return v

def cert():
    rows,_=dense(64,1)
    rng=random.Random(20261211)
    tab=make_table(rows);h=collections.Counter();bydim=collections.Counter()
    for _ in range(2048):
        u=rng.getrandbits(64);ds=fiber(u,64)
        if len(ds)<=8:v=masks(ds)
        else:
            v=np.zeros(256,dtype='uint64')
            for j in ds:
                r=np.frombuffer(rng.getrandbits(256).to_bytes(32,'little'),dtype='uint8')
                v^=np.unpackbits(r).astype('uint64')*j
        x,y=words(v^u);s=syndrome(x,y,tab)
        rank=len(pivots((s^s[0]).tolist()));h[rank]+=1;bydim[(len(ds),rank)]+=1
    integrated=[]
    for entry in json.load(open('fiber.json')):
        if entry['projected_integral_rank']>=64:continue
        u=int(entry['base'],16);active=[int(x,16) for x in entry['directions']]
        others=[x for x in fiber(u,64) if x not in active]
        d=masks(active);values=[]
        for off in masks(others):
            x,y=words(d^off^u)
            values.append(project(int(np.bitwise_xor.reduce(x))|(int(np.bitwise_xor.reduce(y))<<64),rows))
        integrated.append(dict(q=len(active),all_cosets=len(values),full_integral_rank=len(pivots(values))))
    return dict(ranks=h,by_dimension=[(d,r,f) for (d,r),f in sorted(bydim.items())],trials=sum(h.values()),integral=integrated)
if __name__=='__main__':print(json.dumps(cert(),indent=1))
