"""Integer certificates. Python -B prevents cache files in the inherited wave."""
from fractions import Fraction
from math import log2
from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'deco_w2_axis_sub59_attack'))
from bounds import group_counts, G
from windows import projected_offsets
import numpy as np

def native():
    # Only the two incoming carry breakpoints change with the suffix, see Wave 2.
    groups=max(group_counts(64,6,30,G,u) for u in range(32))
    tiles=1<<47; anchors=5*64*tiles; values=1<<26
    charts=4*64**2
    # Charge both a full group mask query AND its optional continuation.
    cost=2*groups+anchors+values+charts
    print(f"native groups={groups} anchors={anchors} table_values={values} chart_scans={charts}"
          f" combined={cost} log2={log2(cost):.12f}")
    # A separate conservative audit charges one item per stored 64-bit bit plane.
    print(f"word-table entries={37*(1<<20)} bytes={37*(1<<20)*8}")
    print("general mean screen <=12*2^31 log2",log2(12*(1<<31)),
          "axis mean screen <=2^32")
    for b in [6,7,8]:
        counts=[group_counts(64,b,30,G,u) for u in (0,31)]
        print("whole-width groups (suffix endpoints only)",b,counts)

def operators():
    ops=np.zeros((4,16,16),dtype=np.int64)
    for ab in range(4):
        for S in range(1,16):
            reached=[0]*4
            for c in range(4):
                if not S>>c&1:continue
                for p in range(2):
                    for q in range(2):
                        i=p+(ab>>1)+(c>>1);j=q+(ab&1)+(c&1)
                        reached[2*(p^q)+((i^j)&1)] |= 1<<(2*(i>>1)+(j>>1))
            for k in reached:
                if k:ops[ab,S,k]+=1
    return ops

def growth():
    ops=operators()
    length=6
    matrices=np.eye(16,dtype=np.int64)[None,:,:]
    for _ in range(length):
        matrices=np.concatenate([matrices@t for t in ops])
    terminal=np.array([s.bit_count() for s in range(16)])
    assert max((matrices@terminal)[:,1])==1918
    # Iteration only finds a candidate potential. The last integer inequality is the proof.
    v=terminal
    for _ in range(12):
        w=np.max(matrices@v,axis=0)
        v=(w*1000000)//w[1]
    w=np.max(matrices@v,axis=0)
    lam=max(Fraction(int(w[i]),int(v[i])) for i in range(1,16))
    assert np.all((matrices@v)*lam.denominator <= v*lam.numerator)
    gamma=2-log2(lam)/length
    print("potential",v.tolist(),"block stretch",lam,"gamma",gamma)
    axis=.75*gamma/(5+gamma)
    k=6+sum(pos>=30 for _,pos in projected_offsets())
    assert k==37
    general=.75*gamma/(6+(k+1)*gamma)
    assert 29/64+general < 33/64-general/gamma and general < 1/64
    print("axis n coefficient",1-axis,"b/n",axis/gamma,
          "general n coefficient",1-general,"b/n",general/gamma,"w/n",general)
    print("fixed finite odd stride axis b/n=1/8, exponent=7/8")
    P=1<<59;Gmax=103642815010922336
    E=((2*(1<<17)+1)*((1<<33)-1)+(1<<17)-1+(2<<32))+(63<<20)
    print("native axis shared sorted index entries",1<<44,"radius",E,
          "mean raw postings log2",log2(Gmax*64*(E+1)/P),
          "mean member checks log2",log2(E+1))
    return gamma

if __name__=='__main__':
    native(); growth()
