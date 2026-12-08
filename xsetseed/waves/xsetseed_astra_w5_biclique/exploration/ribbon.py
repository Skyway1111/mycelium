"""Exact Fourier certificate for stationary hard-core Markov noise on a path."""
from fractions import Fraction as F
import json


def hull(points):
    points = sorted(set(points))
    def half(order):
        h = []
        for p in order:
            while len(h) >= 2:
                a,b = h[-2:]
                if (b[0]-a[0])*(p[1]-a[1]) > (b[1]-a[1])*(p[0]-a[0]):
                    break
                h.pop()
            h.append(p)
        return h
    return half(points)[:-1] + half(reversed(points))[:-1]


def compute(q,rho):
    def transition(x,y):
        return (1-q)*x + q*y,x
    w = [(F(1),F(1)),(-F(1),-F(1))]
    for i in range(60):
        aug = list(w)
        for p in w:
            z = p
            for _ in range(2):
                z = transition(*z)
                aug.append((z[0]/rho,-z[1]/rho))
        v = hull(aug)
        if set(v) == set(w):
            break
        w = v
        if max(abs((x+q*y)/(1+q)) for x,y in w)>1: return None
    else: return None
    return w


if __name__ == '__main__':
    for q in [F(1,4),F(27,100),F(3,10),F(1,3),F(7,20),F(9,25),F(3,8),F(2,5)]:
        w=compute(q,F(3,5))
        print(q, None if w is None else (len(w),[[str(x),str(y)] for x,y in w]))
