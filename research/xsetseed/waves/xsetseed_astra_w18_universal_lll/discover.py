"""Enumerate every certificate in a given coefficient box, including non-LLL minima."""
import argparse
import json
from verify import center

def candidates(kind,n,J,p,dmax,cmax,rmax,I=1,C=1):
    b=(27*n+32)//64;B=1<<b
    if kind=='scalar':
        for d in range(1,dmax+1,2):
            r=center(d*J,1<<p)
            if abs(r)<=rmax:yield (d,r)
    elif kind=='retained':
        for d in range(1,dmax+1,2):
            for c in range(-cmax,cmax+1):
                r=center((d+B*c)*J,B*B)
                if abs(r)<=rmax:yield (d,c,r)
    elif kind=='independent':
        a=center(J,B);c=center((J-a)//B,B)
        if abs(a)<=rmax and abs(c)<=cmax:yield (a,c)
    else:
        for q in range(1,dmax+1):
            for tilt in range(-cmax,cmax+1):
                e=center(I*(q*B*C-tilt),B*B)
                if abs(e)<=rmax:yield (q,tilt,e)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=('scalar','retained','independent','joint'))
    for k in ('n','J','precision','dmax','cmax','rmax'):parser.add_argument(k,type=lambda x:int(x,0))
    parser.add_argument('--I',type=lambda x:int(x,0),default=1)
    parser.add_argument('--C',type=lambda x:int(x,0),default=1)
    args=parser.parse_args()
    for v in candidates(args.kind,args.n,args.J,args.precision,args.dmax,args.cmax,args.rmax,args.I,args.C):print(json.dumps(v))
if __name__=='__main__':main()
