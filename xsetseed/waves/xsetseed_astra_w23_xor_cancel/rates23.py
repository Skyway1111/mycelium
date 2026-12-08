"""Outward-rounded enclosures. Decimal sqrt, ln and exp are correctly rounded."""
from decimal import Decimal as D, getcontext
getcontext().prec = 65


class I:
    def __init__(self, lo, hi=None):
        self.lo = D(lo)
        self.hi = D(hi) if hi is not None else self.lo

    @classmethod
    def hull(cls, values):
        return cls(min(values).next_minus(), max(values).next_plus())

    def __add__(self, b):
        return I.hull([self.lo+b.lo,self.hi+b.hi])

    def __sub__(self,b):
        return I.hull([self.lo-b.hi,self.hi-b.lo])

    def __mul__(self,b):
        return I.hull([x*y for x in (self.lo,self.hi) for y in (b.lo,b.hi)])

    def __truediv__(self,b):
        assert b.lo*b.hi > 0
        return I.hull([x/y for x in (self.lo,self.hi) for y in (b.lo,b.hi)])

    def sqrt(self):
        return I.hull([self.lo.sqrt(),self.hi.sqrt()])

    def ln(self):
        return I.hull([self.lo.ln(),self.hi.ln()])

    def exp(self):
        return I.hull([self.lo.exp(),self.hi.exp()])

    def __pow__(self,b):
        return (self.ln()*b).exp()


def lg(x):
    return x.ln()/I(2).ln()


def show(name,x):
    scale = D(10)**12
    lo = (x.lo*scale).to_integral_value(rounding='ROUND_FLOOR')/scale
    hi = (x.hi*scale).to_integral_value(rounding='ROUND_CEILING')/scale
    print(name, f"[{lo:.12f}, {hi:.12f}]")


one,two=I(1),I(2)
q=two.sqrt()/(one+two.sqrt())
c=lg((one+two.sqrt())/two)
gamma=one-c
alpha=one/(one+gamma)
theta=I(27)/I(275)
u=one-q
B10=u*((one-theta)**(I(0)-gamma))
B11=q*((one+theta)**(I(0)-gamma))
rho=(u+B11+((u-B11)*(u-B11)+I(4)*q*B10).sqrt())/two
base=I(20)/(one+gamma-lg(rho))
show("record tilt q",q)
show("list coefficient c",c)
show("fixed cut identity exponent",I(44)+I(20)/(one+gamma))
show("adaptive rational-score moment radius",rho)
show("adaptive base cut",base)
show("adaptive maximum cut",base*(one+lg(one+theta)))
show("adaptive rational-score time",I(44)+base)

theta_h=one/I(8)
bh=u*((one-theta_h)**(I(0)-c))
dh=q*((one+theta_h)**(I(0)-c))
rho_h=(u+dh+((u-dh)*(u-dh)+I(4)*q*bh).sqrt())/two
phi=one/(one+lg(one+theta_h))
g_h=I(20)/(one+gamma-phi*lg(rho_h))
show("adaptive-hole time with original minor promise",I(44)+g_h)
show("adaptive-hole fixed 11.5T time",I(64)-gamma*I('11.5')+phi*I('11.5')*lg(rho_h))

def hfun(s):
    w=q*s
    return (two**(I(0)-gamma))*((u**alpha+w**alpha)**(one/alpha)) - s*(u+w)


lo,hi=D('.98'),D(1)
assert hfun(I(lo)).lo>0 and hfun(I(hi)).hi<0
for _ in range(90):
    mid=(lo+hi)/2
    value=hfun(I(mid))
    if value.lo>0: lo=mid
    else:
        assert value.hi<0
        hi=mid
s=I(lo,hi)
star=u+q*s
show("minimax public-score moment radius",star)
show("minimax public-score time in base-core bound",I(44)+I(20)/(one+gamma-lg(star)))
show("mixed-permutation displaced fraction cutoff",(I('.4')-c)/(I('.5')-c))
show("symmetric perturbation rank cutoff per T",I(5)-I('12.5')*c)
show("5T displaced at 12T list",I(52)+I('2.5')+I(7)*c)
show("rank T at 12T list",I(53)+I(12)*c)
show("asymmetric (12,11) list",I('52.5')+I(11)*c)
show("interior hole (11.3,.6) list",I('52.7')+I('10.7')*c)
show("two small stride digits, 15.5T cut list",I(64)-I('15.5')*gamma)
show("two small stride digits, 15.875T cut list",I(64)-I('15.875')*gamma)
show("two 30T stride digits, optimized height T",I(64)-gamma*I(49)/(one+two*gamma))
show("two 30T stride digits, bounded height",I(64)-gamma*I(50)/(one+two*gamma))
show("divisible e=17T, maximal identity cut",I(64)-gamma*I(64)/I(3))
show("two 30T stride digits, 20T cut list",I(64)-I(20)*gamma)
show("divisible e=4T fixed-cut time",I(40)+I(24)/(one+gamma))
