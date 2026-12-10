"""Integer/rational enclosures of the carry, saddle, and matrix rates."""
from fractions import Fraction as F
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from shared import HERE
from rates import Interval, interval, root, log2, alpha, beta, beta0, d, goal, q, m, available, high, low, upper, envelope


def ceilq(x):
    return -(-x.numerator//x.denominator)


def transfer():
    v=root(lambda x:x**5-x**3-1)
    def mark(x):
        return root(lambda z:2*z*z-x*z-1-x*x)
    lam=Interval(mark(v.lo).lo,mark(v.hi).hi)
    markov=2*alpha-log2(lam)
    print('1-or-2 L1 lambda and sharp saving',lam.show(),markov.show())
    assert markov.hi<F('0.052')
    with TemporaryDirectory(dir=HERE) as scratch:
        exe=str(Path(scratch)/'transfer')
        run(['g++','-std=c++20','-O3','-Wall','-Wextra',str(HERE/'transfer.cpp'),'-o',exe],check=True)
        def rows(sign):
            a=v.hi if sign=='upper' else v.lo
            z=a*(1<<40)
            root_grid=ceilq(z) if sign=='upper' else z.numerator//z.denominator
            raw=run([exe,'24',sign],input=str(root_grid),text=True,capture_output=True,check=True)
            return {b:F(x,y) for b,x,y in (map(int,s.split()) for s in raw.stdout.splitlines())}
        hi,lo=rows('upper'),rows('lower')
    for b in (12,14,16,18,20,24):
        gam=2*alpha-Interval(log2(lo[b]).lo,log2(hi[b]).hi)/b
        print('block',b,'averaged upper fraction',str(hi[b]),'saving',gam.show(8))
    gamma=2*alpha-log2(hi[24])/24
    # A seam-cut direct hull has at most two cells of dimension <= the parent.
    ceiling=2*alpha-log2(lo[24])/24+F(1,24)
    print('optimal arbitrary-split saving in',gamma.show(8),upper(ceiling))
    assert gamma.lo>F('.07239') and ceiling.hi<F('.115')
    gain=F('.07239')
    k=(goal-alpha*(64-q-4))/(1-alpha-gain)
    assert (2*k+beta0*(64-q-k)-4*beta).hi < goal.lo
    print('paired, all K2 block cutoff K1 and joint',(31+k).show(),(95+k).show())
    capped=(goal-alpha*(64-q-4))/(1-alpha-ceiling)
    print('strongest cutoff from first-tilt substitution alone, upper',upper(31+capped))
    # Check both stopping boundaries for every cell at the maximum cutoff:
    # U=v-k, X=-i-2k+R, 0<=R<=2k. Lower boundary -U, upper U/2.
    assert (64-q-k-4-2*k).lo>0 and (64-q-k).lo>0
    k_aff=F(3)
    affine=high(k_aff+alpha*(64-q-7-k_aff)-gain*k_aff,
                k_aff+beta0*(64-q-k_aff)-7*beta-gain*k_aff)
    assert affine.hi<goal.lo and (64-q-k_aff-7-2*k_aff).lo>0
    print('XOR-pinned affine chart every K1 and K2, fixed-chart upper joint, rate, H exponent',
          (128-m).show(),upper(affine),upper(affine/d))
    c=F('1.729')
    cost=high(c+alpha*(64-q-4-c)-gain*c,2*c+beta0*(64-q-c)-4*beta)
    print('paired point free K1, rate, H exponent',31+c,upper(cost),upper(cost/d))
    assert cost.hi<goal.lo


def saddles():
    print('d/T, target/T',d.show(),goal.show())
    c=(d-20)/2
    e=F('9.65')
    f=2*c+e-7
    U=64-27-c
    rate=f+high(alpha*(U-e),beta0*U-beta*e)
    assert e+27<(37-c).lo and rate.hi<goal.lo
    ep=(goal-2*c+7-alpha*U)/(1-alpha)
    assert ep.hi<37-27-c.hi and (beta0*U-beta*ep).hi<(alpha*(U-ep)).lo
    print('folded all K2 K1, rate, H exponent, approached joint',e,upper(rate),upper(rate/d),(64+ep).show())
    z=F(18)
    e=F(36)
    p,h=64-e,e-z
    j=e-27
    f=2*c+z-7
    small=2*c+j-7
    rawend=27+c
    overlap=rawend-(p+z-27)
    assert (p-rawend).lo>0 and overlap.lo>0
    E=high(f,j+small,d+4*h-j-overlap-64)
    assert E.hi<goal.lo
    emax=(goal+61-2*c)/2
    # z rises to the list endpoint while preserving the overlap and the lift bound.
    zz=goal+7-2*c
    ov=rawend-(64-emax+zz-27)
    assert (d+4*(emax-zz)-(emax-27)-ov-64).hi <goal.lo
    print('balanced folded e1=e2, rate, H exponent, approached joint',e,upper(E),upper(E/d),(2*emax).show())
    # Long-run domain split at 9T. For short runs this is Wave 20's envelope.
    E=F(43)
    g=q+E-64
    u=F('1.05')
    z=F('5.0')
    short=envelope(E,0,z,available,u,0,9)
    exact=d-9
    simple=(m+E-q)/3
    cost=high(short,exact,simple)
    assert cost.hi<goal.lo
    # Limit by taking ell -> D-A, the shortest density-counted long run.
    ell=d-goal
    gs=(11*goal-5*(ell+64-2*q)+7*available)/9
    Esc=64-q+gs
    zs=(ell+64-2*q+gs-available-goal)/2
    us=goal-gs-available
    assert us.lo>0 and us.hi<available.lo and zs.hi<ell.lo
    env=envelope(Esc,0,zs,available,us,0,ell)
    assert env.hi-goal.lo<F(1,10**12)
    print('paired every K1 E, short, direct count, sparse digit, rate/H, approached E',
          E,upper(short),upper(exact),upper(simple),upper(cost/d),Esc.show())
    # Show the exact limit of this three-key short-run cost at the 45T test.
    g=q+45-64
    assert (goal-g).hi<available.lo and (goal-g).lo>0
    assert ((5*ell+3*g-2*goal)/2).lo>goal.hi  # z >= ell already exceeds the list budget.
    maxz=(4*goal-3*g)/5
    assert (ell+45-q-2*maxz-available).lo>goal.hi
    print('45T in the short-run split: z upper, required lift lower',
          upper(maxz),(ell+45-q-2*maxz-available).show())


def matrix_rates():
    r=root(lambda x:x*x-2)
    c=log2((1+r)/2)
    g=F('11.5')
    rate=high(64-g+c*g,44+g)
    assert rate.hi<F('55.63')
    eq=20/(2-c)
    print('coset log inflation, g, rate, approached optimum at g',
          c.show(),g,upper(rate),eq.show(),upper(44+eq))
    # Without averaging the phase list cost is n-g+g/2.
    assert F(64)-g+g/2>F('56.5')


if __name__=='__main__':
    transfer()
    saddles()
    matrix_rates()
