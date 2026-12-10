"""Integer vector identities for the alternating support and its doubling limit."""
from collections import Counter
from language import START,FINAL,advance,full_trans


def closure(starts,top):
    seq=[full_trans(g,g,g if top else -1,3 if top else 1) for g in (1,0)]
    states=list(set(starts))
    index={s:i for i,s in enumerate(states)}
    rows=[]
    for s in states:
        dest=Counter(advance(advance(s,t),v) for t in seq[0] for v in seq[1])
        for v in dest:
            if v not in index:
                index[v]=len(states);states.append(v)
        rows.append({index[v]:count for v,count in dest.items()})
    return states,rows


def mul(rows,v):
    return [sum(c*v[i] for i,c in row.items()) for row in rows]


def certificate():
    x,A=closure([START],True)
    y,B=closure(x,False)
    ix={s:i for i,s in enumerate(y)}
    f=[int(bool(s&FINAL)) for s in y]
    v=mul(B,f); w=mul(B,v); z=mul(B,w)
    assert all(t==5*b-4*a for a,b,t in zip(v,w,z))
    # h=(B^2-B)f/12 is the limiting normalized double-phase vector.
    h12=[b-a for a,b in zip(v,w)]
    assert set(h12)<={0,6,12}
    assert max(abs(3*a-h) for a,h in zip(v,h12))<=12
    hx=[h12[ix[s]] for s in x]
    ah=mul(A,hx)
    assert mul(A,ah)==[16*i for i in ah]
    assert ah[x.index(START)]==156
    print('alternating states',len(x),len(y),'limiting support',f'{156//12}/16','limiting doubling 16/13')


if __name__=='__main__':
    certificate()
