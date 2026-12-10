from argparse import ArgumentParser
from periodic import PAIRS
from geometry import OLD
from period_query import search
from soft_search import fit


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--scores',action='store_true');args=p.parse_args()
    if args.scores:print('left,right,L,centers,min_affinity_bits')
    else:print('left,right,previous_catalogue_hit')
    for a,b in PAIRS:
        if args.scores:
            for L in (6,7):
                s=sum(int(a[i%len(a)])<<i for i in range(L))
                t=sum(int(b[i%len(b)])<<i for i in range(L))
                r,_,_=fit(L,s,t,20,170)
                print(a,b,L,20,round(r,7),sep=',',flush=True)
        else:print(a,b,search(a,b),sep=',')
