"""Rational enclosures of all reported asymptotic cuts and uniform-target rates."""
from fractions import Fraction as F
import sys
from common import WAVES, saddle_dimension
sys.path.insert(0,str(WAVES/"xsetseed_astra_w18_coupled_elim"))
from certify import interval, log2, root, Interval

def low(*xs):
    xs=list(map(interval,xs))
    return Interval(min(x.lo for x in xs),min(x.hi for x in xs))

def high(*xs):
    xs=list(map(interval,xs))
    return Interval(max(x.lo for x in xs),max(x.hi for x in xs))

def cut(x,lo,hi):
    return high(lo,low(x,hi))

def upper(x,digits=8):
    z=interval(x).hi
    q=-(-z.numerator*10**digits//z.denominator)
    return f'{q//10**digits}.{q%10**digits:0{digits}d}'

d=32*(1-1/(2*root(lambda x:x**128-2**113)-1))
m,q=30-d,7+d
back=q-27
available=4-back
goal=F(111,200)*d
alpha=log2(root(lambda v:v**5-v**3-1))
beta=log2(root(lambda v:1-2*v*(2-v)**2))
beta0=(1-beta)/2

def paired(E,eta,z,v,u,L):
    g,h=high(0,q+E-64),high(0,64-E-q)
    j=low(z,L)
    f=low(j,available)
    v,u=low(v,f),low(u,f)
    j0=low(eta,high(0,64-E-27))
    # Keeping back at an empty digit only enlarges this continuous majorant.
    shared=high(g+high(0,j-h),back+f)
    block=high(g,back+f if eta else 0,back+high(v,u),g+high(0,v-h))
    total=2*z+2*low(z,L+eta)+shared-2*v-u+eta+j0
    return high(total/2,block+u+eta,j0,L+E-q+2*eta-z-j-f)

def envelope(E,eta,z,v,u,lo,hi):
    # On each interval all subtracted terms are affine. The remaining maximum is convex.
    points=[lo,hi,z,z-eta,available,v,u]
    return high(*(paired(E,eta,z,v,u,cut(x,lo,hi)) for x in points))

def certified_pair(E,eta,z,v,u,short=None):
    E,eta,z,v,u=map(lambda x:x if isinstance(x,Interval) else F(str(x)),(E,eta,z,v,u))
    assert (m+eta).hi<=min(64-E,27) and interval(z).hi<=(E-q).lo
    assert (high(0,q+E-64)+low(z,m)).hi<=q.lo
    if short is None:
        return envelope(E,eta,z,v,u,0,m)
    at,zz,vv,uu=map(lambda x:F(str(x)),short)
    return high(envelope(E,eta,zz,vv,uu,0,at),envelope(E,eta,z,v,u,at,m))

def folded(e2,z,original):
    c=(d-20)/2
    f=high(0,z-7)+c if original else z
    # z is between the first and last sites of the long interval in these rows.
    m0=32-z
    U=m0-f
    excess=d-f+m0-(64-2*e2)
    if (excess+U).lo<=0:
        return f+high(0,(U+excess)/3,excess)
    assert (excess+U).lo>=0 and (U/2-excess).lo>=0
    return f+high(alpha*(U+excess),beta0*U+beta*excess)

def main():
    print('D/T',d.show(),'H target/T',goal.show())
    for n in [*range(12,25),64,97,128]:
        nearest=d*n/64+F(1,2)
        assert nearest.lo//1==saddle_dimension(n)==nearest.hi//1
    assert 64-10==64-30+10+10==54 and 2*32==64
    print('rotation window 32T, list and full-modulus proposal exponents 54,54')
    d2,d3=-log2(F(15369776,18653515)),-log2(F(1273239,1325953))
    def digit(w,h,j):
        r=64-2*w
        e=37-h
        assert h/2>=4 and h<=27 and r<=e<=r+w and e+w+j<=64 and 0<=j<=h
        S=4*d3+(h-4)*d2
        return high(h+min(h,max(j,w+j-27,0))+3*j,64-h,h+3*r,64-r-S,27+2*h-S-j)
    for w,h,j in [(F('30.75'),F('21.08'),F('7.91'))]:
        rate=digit(w,h,j)
        assert rate.hi<F('56.5')
        print('one-sided masked digit w,h,j,rate/T',w,h,j,upper(rate))
    w,h=F('29.7'),F(14)
    r,e=64-2*w,37-h
    assert r<=e<=w and h/2>=4 and h<=27
    S=4*d3+(h-4)*d2
    dual=high(4*h,64-h,h+3*r,64-r-S,64-S+h-2*e+r)
    assert dual.hi<F('56.5')
    print('two-sided digit w,h,rate/T',w,h,upper(dual))
    for E,eta,z,v,u,short in [
        ('42','0','5.12',available,'1.6',None),
        ('42.5','0','5.18',available,'1.55',None),
        ('42.6','0','5.18',available,'1.5',None),
        ('40','1.5','5.5',available,'2.4',None),
        ('32.25','4.5','4.625','3.75','2.25',(5,3.125,3,1)),
        ('35','3.5','5.375',available,'2.75',(5,4.25,3.75,1)),
    ]:
        charge=certified_pair(E,eta,z,v,u,short)
        print('paired E,eta,z,v,u,rate/T,rate/d',E,eta,z,upper(v,5),u,upper(charge),upper(charge/d))
        assert charge.hi<goal.lo
    g=(11*goal-5*(m+64-2*q)+7*available)/9
    E=64-q+g
    z=(m+64-2*q+g-goal-available)/2
    u=goal-g-available
    assert 0<u.lo<u.hi<available.lo and available.hi<g.lo<g.hi<z.hi+1 and z.hi+available.hi<m.lo
    # Endpoint equalities are algebraic. The envelope checks every other run length.
    reached=envelope(E,0,z,available,u,0,m)
    assert (reached-goal).hi<F(1,10**12) and (reached-goal).lo>-F(1,10**12)
    print('paired approached E,g,z,u',*(v.show() for v in (E,g,z,u)))
    # At E=45 the full run rules out z >= m via the balanced list. For z<m,
    # the list, prefix block and lift together require g <= the endpoint above.
    g45=q+45-64
    assert ((5*m+g45-3*available)/2).lo>goal.hi and g45.lo>g.hi
    for e,z,orig in [(F(12),F(11),False),(F(19),F(18),True)]:
        rate=folded(e,z,orig)
        assert rate.hi<goal.lo
        print('folded original,e1,e2,z,rate/T,rate/d',int(orig),32,e,z,upper(rate),upper(rate/d))
    re=2*goal-d/2
    oe=re+7-(d-20)/2
    for endpoint,offset,original in [(re,0,False),(oe,7-(d-20)/2,True)]:
        slack=F(1,10000)
        assert folded(endpoint-3*slack,goal+offset-slack,original).hi<goal.lo
    print('folded approached e2, reflected and original at e1=32',re.show(),oe.show())
    print('paired fixed-stride high K1 band', (64-m).show())
    print('paired fixed-stride approached joint upper bits/T', (64-m+E).show())
    print('independent lower stride choices in bits/T', (64-2*d-m).show())

if __name__=='__main__':
    main()
