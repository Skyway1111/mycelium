"""Full label-pair normalization on two overlapping seven-bit score dictionaries."""
from functools import cache
from itertools import product
from fractions import Fraction
import argparse,csv
import numpy as np
from seam_scores import HERE,DEN,ENT,PROB,PRICE,canonical,shear,upper_moment,law,log_counts
from structural import site,edgecount

@cache
def endpoints(s,t):
    a,b,mx,my,h=canonical(7,s,t);assert (a,b)==(0,0)
    with np.load(HERE/'score7.npz') as f:return f['U'][np.arange(128)^mx].astype(np.int64),f['V'][shear(np.arange(128)^my,7,h)].astype(np.int64)

@cache
def edge_data(s,t):
    A,B=endpoints(s,t);p,q=np.indices((128,128));C=np.zeros((128,128),bool)
    for i,j in product(range(2),repeat=2):C[p^q,((p+s+i)^(q+t+j))&127]=True
    x,y=np.where(C);idx=np.full(C.shape,-1,np.int64);idx[x,y]=np.arange(len(x))
    P=law(A[x],B[y]);E1=(P*A[x]).sum(1);E2=(P*B[y]).sum(1);H=(P*log_counts(A.shape[1])[P]).sum(1)
    return idx,P,E1,E2,H

def scales(A,B,d):
    M=1<<d;P=17;S=1<<P;u=128//M
    modulus=u*(1<<(42-P));v=np.arange(128)
    def fixed(Z,groups):
        return np.stack([(upper_moment(Z[groups==s]).sum(0)+modulus-1)//modulus for s in range(M)])
    C,D=fixed(A,v>>(7-d)),fixed(B,v&(M-1))
    assert M*int(C.max())*int(D.max())<1<<62
    upper=C.T@D;target=M*S*S
    shifts=np.ceil(np.log2(upper/target)*DEN/8).astype(np.int64)
    for _ in range(10):
        bad=upper.astype(object)*upper_moment(-shifts)>(target<<42)
        if not np.any(bad):return shifts
        shifts[bad]+=1
    raise ArithmeticError('outward moment bound')

def physical(L,s,t):
    # Expand determinized carries into distinct full (left,right) pairs once.
    x=np.array([0],np.int32);y=x.copy();state=np.array([15],np.uint8)
    for j in range(L):
        a,b=s>>j&1,t>>j&1;XX=[];YY=[];SS=[]
        for v,w in product(range(2),repeat=2):
            lut=np.array([site(a,b,c,v,w) for c in range(16)],np.uint8);q=lut[state];keep=q!=0
            XX.append(x[keep]+(v<<j));YY.append(y[keep]+(w<<j));SS.append(q[keep])
        x,y,state=np.concatenate(XX),np.concatenate(YY),np.concatenate(SS)
    assert len(x)==edgecount(L,s,t,15)
    return x,y

def run(L,s,t):
    d=14-L;h=L-7;low=(s&127,t&127);high=(s>>h,t>>h)
    A,B=endpoints(*low);C,D=endpoints(*high);U,V=scales(A,C,d),scales(B,D,d)
    i,p,l1,r1,H1=edge_data(*low);j,q,l2,r2,H2=edge_data(*high);x,y=physical(L,s,t)
    left=i[x&127,y&127];right=j[x>>h,y>>h];assert min(left)>=0 and min(right)>=0
    assert PROB**2*max(int(abs(U).max()),int(abs(V).max()))<1<<62
    pu,pv=p@U,p@V
    den=PROB**2*ENT;factor=ENT//DEN;gain=den*10;cut=0;worst=None
    for pos in range(0,len(x),1024):
        a,b=left[pos:pos+1024],right[pos:pos+1024];w=q[b]
        l=(l1[a]+l2[b])*PROB-(pu[a]*w).sum(1)
        r=(r1[a]+r2[b])*PROB-(pv[a]*w).sum(1)
        H=(H1[a]+H2[b])*PROB
        assert 10*factor*max(int(np.abs(l).max()),int(np.abs(r).max()))+int(H.max())<1<<63
        # Test the balanced common-threshold cover with the actual label-pair corrections.
        z=np.minimum(l,r)*factor;val=np.minimum(10*z-H,2*z);c=int(val.argmin());lo=int(val[c])
        if lo<gain:gain=lo;worst=(int(x[pos+c]),int(y[pos+c]))
        cut=max(cut,int(2*z.max()))
    return L,s,t,d,len(x),gain,cut,den,(gain*PRICE)//den,*worst

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');o=ap.parse_args()
    # Include genuinely nonconstant strides even at the two most overlapped widths.
    rows=[(10,0,0),(10,512,0),(11,0,0),(11,1024,0),(12,0,0),(12,992,992),(13,0,0),(13,32,32),(13,0,4032),(14,0,0),(14,0,64),(14,0,8064)]
    if o.smoke:print(*run(*rows[0]),flush=True);return
    with (HERE/'coupled-prices.csv').open('w') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow('width s t overlap edges price_num cut_num denominator microbits_floor worst_x worst_y'.split())
        for case in rows:
            row=run(*case);out.writerow(row);f.flush();print(*row[:5],row[8],flush=True)
if __name__=='__main__':main()
