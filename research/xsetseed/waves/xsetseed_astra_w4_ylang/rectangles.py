"""Exact small-block rectangle area bounds, with both incoming carries free."""
import json
from fractions import Fraction


def graph(b,g,h):
    s=1<<b; rows=[0]*s
    for x in range(s):
        for y in range(s):
            a=x^y
            for i in (0,1):
                for j in (0,1):
                    rows[a] |= 1<<(((x+g+i)^(y+h+j))&(s-1))
    return rows


def census(b,g,h):
    rows=graph(b,g,h); s=len(rows)
    common=[(1<<s)-1]*(1<<s)
    edge_count=sum(x.bit_count() for x in rows)
    max_area=0
    for xs in range(1,len(common)):
        lsb=xs&-xs
        common[xs]=common[xs^lsb]&rows[lsb.bit_length()-1]
        max_area=max(max_area,xs.bit_count()*common[xs].bit_count())
    # Squared geometric-mean replication lower bound and the square of the
    # quantity max(mean replication)^3 * edge density. All integral arithmetic.
    load2=Fraction(edge_count**2,s*s*max_area)
    obstruction2=load2**3 * Fraction(edge_count,s*s)**2
    return dict(b=b,g=g,h=h,edges=edge_count,max_rectangle_area=max_area,
                load2=str(load2),obstruction2=str(obstruction2))


if __name__=='__main__':
    output=[]
    for b in (1,2,3):
        cases=[census(b,g,h) for g in range(1<<b) for h in range(1<<b)]
        output.append(max(cases,key=lambda x: Fraction(x['obstruction2'])))
    for g,h in [(5,10),(3,6),(0,0),(4,2),(7,11)]:
        output.append(census(4,g,h))
    print(json.dumps(output,indent=2))
