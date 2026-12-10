"""Warp shared-load transaction model. A 128-byte transaction has 32 four-byte banks."""
import csv
import random
from collections import Counter
from bench import fixed
M=(1<<64)-1
K=0xbf58476d1ce4e5b9
G=0x9e3779b97f4a7c15
X=0x6a09e667f3bcc909
rng=random.Random(0x2a5080)
def wavefronts(index,words):
    phases=[]
    lanes=32//words
    for i in range(0,32,lanes):
        addresses={v*words+k for v in index[i:i+lanes] for k in range(words)}
        phases.append(max(Counter(addr%32 for addr in addresses).values()))
    return phases
with open('logs/banks.csv','w') as out:
    writer=csv.writer(out)
    writer.writerow('b layout branch phases average_wavefronts_per_phase max_wavefronts'.split())
    for b in range(3,7):
        n=1<<b; j=60-b; m=30-b; top=(1<<(b+4))-1
        def anchor(base,k):
            v=(((base^(base>>30))&((1<<j)-1))&~((n-1)<<m))|(k<<m)
            y=v*K&M
            return y>>j,(y>>(j-27))&top
        result={}
        for _ in range(96):
            lane_data=[]
            for lane in range(32):
                if lane%n==0:
                    base=((rng.getrandbits(64)&~31)|((1000^X)&31))&~((n-1)<<m|(n-1)<<j)
                    tr=(base+G)&M
                    pivots=[((tr&~((n-1)<<m))+(c<<(m+b)))&M for c in range(2)]
                    anchors=[[anchor(((v&~((n-1)<<j))+(d<<(j+b)))&M,k) for k in range(n)] for v in pivots for d in range(2)]
                k=(lane+(32 if b==6 and _%2 else 0))%n
                lane_data.append((base,tr,pivots,anchors,k,anchor(base,k)))
            for q in range(n):
                lo=[];hi=[]
                for base,tr,pivots,anchors,k,(t,middle) in lane_data:
                    ps=(q^k)+((tr>>m)&(n-1))
                    c=ps>>b; pv=pivots[c]; qs=q+((pv>>j)&(n-1))
                    ht,hm=anchors[2*c+(qs>>b)][(ps^qs)&(n-1)]
                    lo.append(middle^((t+(q+(base>>j))*K)&top))
                    hi.append(hm^((ht+(q+(pv>>j))*K)&top))
                for branch,ids in [('lo',lo),('hi',hi)]:
                    for layout,words,idx in [('u64',2,ids),('u32',1,ids),('xor-bank',2,[v^(v>>4) for v in ids])]:
                        result.setdefault((layout,branch),[]).extend(wavefronts(idx,words))
        for (layout,branch),vals in result.items():
            writer.writerow([b,layout,branch,len(vals),sum(vals)/len(vals),max(vals)])
