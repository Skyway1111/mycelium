"""Independent exhaustive physical scans at every requested width."""
import argparse
from random import Random
from hull import band,digit_hull,Elim,inverse_mixer,lin,mix,shifts,translation
from saddle import coupled,instance
from windows import solve,windows
from topdigit import solve as top_digit
from consequences import folded,range_seeds
from audit import U64,domain,forward,matrix,table,vinv,vmul
from verify import oracle


def check(n,task):
    rng = Random(0x19C70000+n)
    N = 1 << n
    a,b = shifts(n)
    d = round(.313983468*n)
    def emit(name,ref,answer,points,counts,labels=()):
        ans = sorted(answer)
        assert ref==ans,(n,name,labels,len(ref),len(ans),ref[:8],ans[:8])
        print(n,name,points,len(ref),*counts,*labels,sep=',',flush=True)
    if task=='hull':
        for case in range(2):
            l,r = matrix(n,rng,'split' if case else 'full')
            k1,k2 = rng.getrandbits(n)|1,rng.getrandbits(n)|1
            start,width = (0,n) if n<64 else (3,18)
            x = rng.getrandbits(n)
            base = x&~band(start,start+width)
            D = (sum(1 << i for i in range(start,n,2)) if not case else
                 ((rng.getrandbits(n-start-1)|1) << (start+1))) % N
            inv = inverse_mixer(n,k1,k2)
            G = (inv((x+D)%N)-inv(x))%N
            t = lin(l,x)^lin(r,(x+D)%N)
            if case and n%2:
                t ^= 1
            ref = oracle(n,k1,k2,G,l,r,t,base,band(start,start+width),D,n==64)
            for cap,policy,four in ((2,'boundary',False),(2,'optimal',True),(5,'optimal',False)):
                counts = [0]*3
                words = translation(n,l,r,t,D,start,width,[(base%(1 << start),base >> (start+width))],
                                    n,counts,cap,policy,four)
                hits = (inv(v) for v in words if mix(inv(v)+G,n,k1,k2)==(v+D)%N)
                emit('hull',ref,hits,1 << width,counts,(case,cap,policy,int(four)))
    if task=='strip':
        width = min(n-3,14)
        start = 2
        end = start+width
        rank = width+1
        l = [rng.getrandbits(rank) for _ in range(n)]
        r = [rng.getrandbits(rank) for _ in range(n)]
        labels = [(0,0),(1,1),(2,0)]
        D = (rng.getrandbits(n-start)|1) << start
        x = (rng.randrange(1 << width) << start)|2
        if n in (12,64):
            D,r = 0,l
        t = lin(l,x)^lin(r,(x+D)%N)
        lt,rt = table(l),table(r)
        ref = []
        for low,high in labels:
            for words in domain(low|(high << end),band(start,end)):
                nxt = (words+U64(D))&U64(N-1)
                ref.extend(map(int,words[(vmul(words,lt)^vmul(nxt,rt))==U64(t)]))
        for cap,policy in ((2,'boundary'),(5,'optimal')):
            counts = [0]*3
            ans = translation(n,l,r,t,D,start,width,labels,rank,counts,cap,policy)
            emit('strip',sorted(ref),ans,len(labels) << width,counts,(cap,policy))
    if task=='range':
        l,r = matrix(n,rng,'split' if n%2 else 'full')
        k1,k2 = rng.getrandbits(n)|1,rng.getrandbits(n)|1
        G = rng.getrandbits(n)
        width = n if n<64 else 17
        x = rng.getrandbits(n)
        base = x&~((1 << width)-1)
        u = inverse_mixer(n,k1,k2)(x)
        y = mix(u+G,n,k1,k2)
        length = (1 << max(2,width//4))-1
        start = (y-x-rng.randrange(length))%N
        t = lin(l,x)^lin(r,y)
        lt,rt = table(l),table(r)
        ref = []
        for blk in domain(base,(1 << width)-1):
            seed = blk if n<64 else vinv(blk,n,k1,k2)
            xl,_ = forward(seed,n,k1,k2)
            xh,_ = forward(seed+U64(G),n,k1,k2)
            ok = (((xh-xl-U64(start))&U64(N-1))<U64(length))&((vmul(xl,lt)^vmul(xh,rt))==U64(t))
            ref.extend(map(int,seed[ok]))
        counts = [0]*4
        emit('range',sorted(ref),range_seeds(n,k1,k2,G,l,r,t,start,length,counts,base,width),1 << width,counts)
    if task=='fold':
        mask = (1 << d)-1
        s0 = rng.getrandbits(a)&~mask
        base = s0|(s0 << a)
        G = (N-1-mask-2*base)%N
        p = n//2
        k1 = 1+((rng.getrandbits(n-p)|1) << p)
        hi = max(1,n//8)
        k2 = 1+((rng.getrandbits(hi)|1) << (n-hi))
        l,r = matrix(n,rng,'split' if n%2 else 'full')
        u = base|(rng.getrandbits(d)&mask)
        t = lin(l,mix(u,n,k1,k2))^lin(r,mix(u+G,n,k1,k2))
        ref = oracle(n,k1,k2,G,l,r,t,base,mask)
        counts = [0]*3
        emit('fold',ref,folded(n,k1,k2,G,base,mask,p,l,r,t,counts),1 << d,counts)
    if task=='saddle':
        s = n-a+d
        q = s-b
        for case in range(4):
            p = (b,q,min(n-q,q+max(1,n//18)),max(a-d,q-1))[case]
            k = (1,3,5,1)[case]
            while (a-d)+(k-1).bit_length()>min(p,b):
                k=k//2|1
            k1 = rng.getrandbits(n)|1
            k2 = k+((rng.getrandbits(n-p)|1) << p)
            G,base,free = instance(n,d,k1,rng.getrandbits(n),rng.getrandbits(n))
            l,r = matrix(n,rng,'split' if case==1 and n<64 else 'full')
            u = base|(rng.getrandbits(n)&free)
            t = lin(l,mix(u,n,k1,k2))^lin(r,mix(u+G,n,k1,k2))
            if case==1 and n%2:
                t ^= 1
            ref = oracle(n,k1,k2,G,l,r,t,base,free)
            for z in ([None,0] if n<64 else [None]):
                counts = [0]*3
                emit('saddle',ref,coupled(n,d,p,k1,k2,G,base,free,l,r,t,counts,z),
                     1 << d,counts,(case,p,k,z))
    if task in ('top','pairedtop'):
        extended = task=='pairedtop'
        p = min(range(1,n//3+1),key=lambda j:(int((n-j)%2!=0),abs(64*j-(3 if extended else 4)*n)))
        l,r = windows(n,p,rng)
        for case in range(2 if n==64 else 1):
            h = round((19.5 if extended else 16)*n/64) if not case else 8
            split = h//2
            extra = min(h,n-(n-b-h+(n-p)//2),max(1,round(5.1*n/64)) if not case else 2) if extended else 0
            k1,k2,G = rng.getrandbits(n)|1,rng.getrandbits(n)|1,rng.getrandbits(n)
            free = N-1
            if n==64:
                if case:
                    k1,k2,G = 0xbf58476d1ce4e5b9,0x94d049bb133111eb,0x9e3779b97f4a7c15
                    free = sum(1 << j for j in rng.sample(range(n),18))
                else:
                    G = sum(1 << j for j in range(0,n,2))
                    free = (sum(1 << j for j in (2,2+a,2+2*a,21,21+a,23)) if extended else
                            sum(1 << j for j in range(n) if j%a in (2,3,a-1,a-2,a-8)))
            base = rng.getrandbits(n)&~free
            u = base|(rng.getrandbits(n)&free)
            t = lin(l,mix(u,n,k1,k2))^lin(r,mix(u+G,n,k1,k2))
            if n%5==1 and n<64:
                t ^= 1
            ref = oracle(n,k1,k2,G,l,r,t,base,free)
            counts = [0]*4
            emit(task,ref,top_digit(n,k1,k2,G,l,r,t,p,h,split,counts,base,free,extra),
                 1 << free.bit_count(),counts,(p,h,split,extra))
    if task=='windows':
        p = min(range(1,n//3+1),key=lambda j:(int((n-j)%2!=0),abs(10*j-n)))
        e0 = (n+p)//2
        E = n-b
        hb = max(0,min(E-e0,max(1,round(1.25*n/64))))
        ha = max(E-e0,min(b,round(10*n/64)))
        l,r = windows(n,p,rng)
        k1,k2 = rng.getrandbits(n)|1,rng.getrandbits(n)|1
        G = rng.getrandbits(n) if n!=64 else sum(1 << j for j in range(0,n,2))
        free = N-1
        if n==64:
            bottom=n-2*a
            bits = [j for j in range(n) if j%a in (bottom-1,bottom-2,a-1,a-2,a-3)]
            bits += rng.sample(sorted(set(range(n))-set(bits)),19-len(bits))
            free=sum(1 << j for j in bits)
        base = rng.getrandbits(n)&~free
        u = base|(rng.getrandbits(n)&free)
        t = lin(l,mix(u,n,k1,k2))^lin(r,mix(u+G,n,k1,k2))
        instances = [(k1,k2,G,t^(n%3==1))]
        if n==64:
            instances.append((k1,k2,G,t))
            ck1,ck2,cg = 0xbf58476d1ce4e5b9,0x94d049bb133111eb,0x9e3779b97f4a7c15
            instances.append((ck1,ck2,cg,lin(l,mix(u,n,ck1,ck2))^lin(r,mix(u+cg,n,ck1,ck2))))
        for k1,k2,G,target in instances:
            ref = oracle(n,k1,k2,G,l,r,target,base,free)
            counts = [0]*7
            emit('windows',ref,solve(n,k1,k2,G,l,r,target,p,ha,hb,counts,base,free),
                 1 << free.bit_count(),counts,(p,ha,hb))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=('hull','strip','range','fold','saddle','windows','top','pairedtop'))
    ap.add_argument('widths',nargs='*',type=int)
    args=ap.parse_args()
    for n in args.widths or [*range(12,25),64]:
        check(n,args.task)
