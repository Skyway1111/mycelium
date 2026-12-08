import sys
import json
from pathlib import Path
from matrices import rank, rotate, state_step


def scan(steps):
    states=[(1<<i,0) for i in range(64)]+[(0,1<<i) for i in range(64)]
    records=[]
    for t in range(1,steps+1):
        states=[state_step(x,y) for x,y in states]
        for q in range(64):
            C=[x^rotate(y,q,64) for x,y in states]
            for mode in ['state','folded']:
                L,H=C[:64],C[64:]
                if mode=='folded':
                    L,H=[[v^(half[j-31] if j>=31 else 0) for j,v in enumerate(half)] for half in (L,H)]
                RR=[rank(v^H[(j+r)%64] for j,v in enumerate(L)) for r in range(64)]
                OR=[rank(l^rotate(h,r,64) for l,h in zip(L,H)) for r in range(64)]
                records.append(dict(t=t,q=q,coordinates=mode,L=rank(L),H=rank(H),same=RR[0],
                                    input_min=min(RR),input_argmin=RR.index(min(RR)),
                                    output_min=min(OR),output_argmin=OR.index(min(OR))))
    return records

if __name__=='__main__':
    steps=int(sys.argv[1]) if len(sys.argv)>1 else 12
    data=scan(steps)
    if steps==12:
        Path('rotated_observations.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
    else:
        print('observations and coordinate conventions checked',len(data))
