"""Full physical scans at reduced widths and independent native output/cube scans."""
from argparse import ArgumentParser
from random import Random
from adaptive import band, lin, mix, nominal, shifts, signed_mask, translation, unmix
from chain import chain, instance
from audit import domain, forward, matrix, table, vinv, vmul, U64


def oracle(n,k1,k2,G,left,right,target,base,free,D=None,output=False):
    mask = (1 << n)-1
    lt,rt = table(left),table(right)
    hits = []
    for block in domain(base,free):
        if output:
            # Invert the right branch and independently recompute the left one.
            y = (block+U64(D)) & U64(mask)
            u = (vinv(y,n,k1,k2)-U64(G)) & U64(mask)
            x,_ = forward(u,n,k1,k2)
            ok = x == block
        else:
            u = block
            x,_ = forward(u,n,k1,k2)
            y,_ = forward(u+U64(G),n,k1,k2)
            ok = True if D is None else ((y-x)&U64(mask)) == U64(D)
        ok = ok & ((vmul(x,lt)^vmul(y,rt)) == U64(target))
        hits.extend(map(int,u[ok]))
    return sorted(hits)


def run(n, task):
    R = Random(0x18C100+n)
    N = 1 << n
    mask = N-1
    a,b = shifts(n)
    def emit(name,ref,ans,volume,counts):
        hits = sorted(ans)
        assert hits == ref,(n,name,hits[:8],ref[:8],len(hits),len(ref))
        print(n,name,volume,*counts,len(hits),sep=',',flush=True)
    if task == 'hull':
        for case in range(3):
            left,right = matrix(n,R,('full','split','same')[case])
            k1,k2 = R.getrandbits(n)|1,R.getrandbits(n)|1
            x = R.getrandbits(n)
            start,width = (0,n) if n < 64 else (7,18)
            bmask = band(start,start+width)
            base = x & ~bmask
            D = (sum(1 << j for j in range(start,n,2)) if case == 0 else
                 (R.getrandbits(n-start-1)|1) << (start+1) if case == 1 else 0)
            u = unmix(x,n,k1,k2)
            G = (unmix((x+D)&mask,n,k1,k2)-u)&mask
            target = lin(left,x)^lin(right,(x+D)&mask) if case < 2 else 1
            ref = oracle(n,k1,k2,G,left,right,target,base,bmask,D,n==64)
            for B in (2,3,4,5,6):
                for policy in ('bellman','boundary', max(1,(width//B)*2//3)):
                    if isinstance(policy,int) and B*policy > width-(case==1):
                        continue
                    counts = [0]*3
                    ans = (unmix(v,n,k1,k2) for v in translation(n,left,right,target,D,start,width,
                        [(base%(1 << start),base>>(start+width))],n,counts,B,policy)
                        if mix(unmix(v,n,k1,k2)+G,n,k1,k2) == (v+D)&mask)
                    emit(f'hull-{case}-{B}-{policy}',ref,ans,1 << width,counts)
    if task == 'saddle':
        for index in range(3):
            sign = -1 if index==2 else 1
            c = max(0,a-b) if index==2 else 0
            L,top,free,_ = signed_mask(n,c,sign)
            base = R.getrandbits(n) & ~free
            if sign==-1:
                base = (base & ~1)|(1^((base>>a)&1))
            e = 0 if index==0 else min(n-b-top,round(9.7*n/64))
            k1 = (sign+(R.getrandbits(e) << (n-e))) & mask
            k2 = R.getrandbits(n)|1
            G = ((mask^free)-2*base)&mask
            x = base|(R.getrandbits(n)&free)
            left,right = matrix(n,R,'split' if index==1 else 'full')
            target = lin(left,mix(x,n,k1,k2))^lin(right,mix(x+G,n,k1,k2))
            if index==2 and n%2:
                target ^= 1
            ref = oracle(n,k1,k2,G,left,right,target,base,free)
            counts=[0]*3
            emit(f'nominal-{index}',ref,nominal(n,c,base,k1,k2,left,right,target,counts,sign),
                 1 << free.bit_count(),counts)
    if task == 'chain':
        d = round(.313983468*n)
        s = n-a+d
        q = s-b
        for case in range(4):
            e = max(b, min(n-q, round((32,34,35.5,35)[case]*n/64)))
            p = n-e
            H = p+q
            if H <= s or H-(n-b)<2:
                p += max(s+1-H,2-(H-(n-b)))
            assert q<=p<=n-b and s < p+q <= n
            k1 = R.getrandbits(n)|1
            k2 = 1+((R.getrandbits(n-p)|1) << p)
            G,base,free = instance(n,d,k1,R.getrandbits(n),R.getrandbits(n))
            x = base|(R.getrandbits(n)&free)
            left,right = matrix(n,R,('full','same','split','full')[case])
            target = lin(left,mix(x,n,k1,k2))^lin(right,mix(x+G,n,k1,k2))
            if case==1 and n>=17:
                target ^= left[0]
            if case==3 and n%2:
                target ^= 1
            ref = oracle(n,k1,k2,G,left,right,target,base,free)
            extra = {0,n-p-q} if n<64 or case==0 else {min(3,n-p-q)}
            for z in sorted(extra)+[None]:
                counts=[0]*3
                emit(f'chain-{case}-{z}',ref,chain(n,d,p,k1,k2,G,base,free,left,right,target,counts,z),
                     1 << d,counts)

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('task',choices=('hull','saddle','chain'))
    ap.add_argument('widths',nargs='*',type=int)
    args=ap.parse_args()
    for n in args.widths or [*range(12,25),64]:
        run(n,args.task)
