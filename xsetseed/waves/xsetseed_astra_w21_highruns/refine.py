"""Alternate exact minimum-cost assignments of memberships on each single-block side."""
from functools import cache
from itertools import product
from literal import positions,seed_cover,peel,objective,rows


def assign(clusters,graph,penalty):
    n=len(graph); out=[0]*len(clusters)
    for x,neighbors in enumerate(graph):
        candidates=[]
        for j,B in enumerate(clusters):
            hit=B&neighbors
            if hit:candidates.append((penalty+B.bit_count(),hit,j))
        candidates.sort(key=lambda c:(c[0],-c[1].bit_count()))
        chosen=[]
        for cost,hit,j in candidates:
            if not any(hit&~other==0 for _,other,_ in chosen):chosen.append((cost,hit,j))
        options={i:[q for q in chosen if q[1]>>i&1] for i in positions(neighbors)}
        @cache
        def best(need):
            if not need:return 0,()
            i=min(positions(need),key=lambda bit:len(options[bit]))
            ans=(10**20,())
            for cost,hit,j in options[i]:
                if cost>=ans[0]:continue
                c,used=best(need&~hit)
                if cost+c<ans[0]:ans=cost+c,(j,)+used
            return ans
        cost,used=best(neighbors)
        if not used:raise RuntimeError('incomplete dictionary')
        for j in used:out[j]|=1<<x
    return [(a,b) for a,b in zip(out,clusters) if a]


def optimize(L,attempts):
    n=1<<L;graph=rows(L,0,0);best=None
    for i in range(attempts):
        k=(L+i%2)//2;m=3+i%5
        rect=peel(seed_cover(L,k,m,i%2),graph,i)
        for turn in range(6):
            val,(left,right,area)=objective(rect,n)
            if best is None or val<best[0]:best=val,(left,right,area),rect
            clusters=[b for a,b in rect]
            if turn==0 and i%4:
                kk=max(2,k-1+i%3);mm=2+(i//3)%6
                clusters+=[b for a,b in seed_cover(L,kk,mm,1-i%2)]
            rec=assign(list(dict.fromkeys(clusters)),graph,max(1,round(1.5*area/left)))
            rect=[(b,a) for a,b in rec]
    return best


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('L',type=int);p.add_argument('attempts',type=int,nargs='?',default=12)
    args=p.parse_args();val,counts,rect=optimize(args.L,args.attempts)
    for x,need in enumerate(rows(args.L,0,0)):
        covered=0
        for a,b in rect:
            if a>>x&1:covered|=b
        assert need&~covered==0
    print(args.L,val,*counts)
