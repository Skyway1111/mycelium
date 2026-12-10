"""Generate exact lattice directions and matrix/target instances for probe.cpp."""
import sys
from pathlib import Path
from random import Random
from structure import bad_measure, GAMMA, Q

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'xsetseed_astra_w3_lll'))
from lattice import lll


def phases(n, a, b, k, h, g, k1, broad=False):
    modulus = 1 << (n-k)
    if h:
        r = n-h-a
        center = k1*(g + ((1 if broad else 1-(1<<h))<<r)) % modulus
        terms = [(k1 << (r+1), (1<<h) if broad else (1<<h)-1)]
    else:
        center = k1*g % modulus
        terms = [(k1,2*((1<<(n-a))-1))]
    for i in range(b,n,b):
        start = max(0,n-k-i)
        terms.append((1<<start, 2*((1<<(n-i-start))-1)))
    # One extra digit of radius one supplies a unit at constant volume cost.
    if all(c!=1 for c,_ in terms):
        terms.append((1,1))
    terms.sort(key=lambda term: term[0]!=1)
    weights = [w for _,w in terms]
    dual = [[c % modulus for c,_ in terms]]
    for j in range(1,len(terms)):
        dual.append([modulus if i==j else 0 for i in range(len(terms))])
    reduced = lll([[c*w for c,w in zip(row,weights)] for row in dual])
    axes = [(row[0]//weights[0] % modulus, min(modulus//2,sum(map(abs,row))))
            for row in reduced]
    return center, axes


def jobs(widths):
    for n in widths:
        N = 1<<n
        a,b = (30*n+32)//64, (27*n+32)//64
        rng = Random(84589+n)
        for family in range(5):
            h = [1,max(2,n//8),max(2,n//10),max(2,n//8),min(a,n-a)][family]
            g = (rng.randrange(1<<h)|1) << (n-h)
            k1,k2 = (rng.randrange(N)|1 for _ in range(2))
            if family==2:
                k1,k2 = N-1,1+N//2
            if family==3:
                k1,k2 = (N//2 | (1<<(a//2)) | 1), N-3
            def work(k):
                U = sum(min(k,n-i) for i in range(0,n,b))
                return max(n-k, h+U)
            k = min(range(1,b+1), key=work)
            center, axes = phases(n,a,b,k,h,g,k1)
            print('H',n,a,b,k1,k2,g,family,rng.getrandbits(63),k,0,center,
                  len(axes),*(x for axis in axes for x in axis))
        k=max(1,a//4)
        g,k1,k2=(rng.randrange(N)|1 for _ in range(3))
        center,axes=phases(n,a,b,k,0,g,k1)
        print('C',n,a,b,k1,k2,g,1,rng.getrandbits(63),k,0,center,len(axes),
              *(x for axis in axes for x in axis))
        h=max(1,n-a-1)
        g=(rng.randrange(1<<h)|1)<<(n-h)
        center,axes=phases(n,a,b,k,h,g,k1,broad=True)
        print('V',n,a,b,k1,k2,g,0,rng.getrandbits(63),k,0,center,len(axes),
              *(x for axis in axes for x in axis))
        for family in range(4):
            af = a if family!=2 else (3*n)//4
            bf = max(1, (n+16)//32)
            g = [rng.randrange(N)|1, N//3, 0, N-1][family]
            def score(P):
                S = n+2*bf-P
                return P + GAMMA*n*float(bad_measure(Q(af,n),Q(P,n),Q(S,n)))
            P = min(range((n+1)//2+bf,n+1), key=score)
            S = n+2*bf-P
            print('F',n,af,bf,rng.randrange(N)|1,rng.randrange(N)|1,g,
                  family,rng.getrandbits(63),P,S,0,0)
        if n==12:
            print('F',n,9,1,9,11,0,5,312,7,7,0,0)
        P=min(range((n+1)//2+bf,n+1),key=lambda R:
              R+GAMMA*n*float(bad_measure(Q(a,n),Q(R,n),Q(n+2*bf-R,n))))
        print('F',n,a,bf,rng.randrange(N)|1,rng.randrange(N)|1,rng.randrange(N),
              6,rng.getrandbits(63),P,n+2*bf-P,0,0)
        af=max(1,n//8)
        P=min(range((n+1)//2,n+1),key=lambda R:
              R+GAMMA*n*float(bad_measure(Q(af,n),Q(R,n),Q(n-R,n))))
        print('S',n,af,n-1,rng.randrange(N)|1,rng.randrange(N)|1,rng.randrange(N),
              0,rng.getrandbits(63),P,n-P,0,0)


if __name__ == '__main__':
    jobs(map(int,sys.argv[1:]) if len(sys.argv)>1 else range(12,25))

