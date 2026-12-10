"""Compile discrepancy boxes for an affine output fiber and compare complete seed lists."""
import argparse
import csv
import io
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path

HERE=Path(__file__).resolve().parent
PROD=(0xbf58476d1ce4e5b9,0x94d049bb133111eb,0x9e3779b97f4a7c15)
def mask(w): return (1<<w)-1
def band(s,w): return mask(w)<<s
def center(x,q): return (x+q//2)%q-q//2
def segments(bits):
    while bits:
        s=(bits&-bits).bit_length()-1
        w=((bits>>s)^((bits>>s)+1)).bit_length()-1
        yield s,w
        bits^=band(s,w)
def close(bits,b):
    e=0
    while bits: e|=bits; bits>>=b
    return e

@dataclass
class Chart:
    n:int; mode:str; delta:int; s:int; ell:int; L:int; den:int; c:int; r:int
    holes:int; taps:tuple; I:int; J:int; G:int; noise:int; rays:dict; gridbits:int
    def run(self,span,matrix,target,hull=False,rows='',stream=False):
        coeff=[(q%(1<<self.gridbits),radius) for q,radius in self.rays.items() if radius and q%(1<<self.gridbits)]
        # Equal rays share a radius when a joint lattice relation merges them.
        d=len(coeff)
        query=' '.join(map(str,[self.gridbits,d,-1,self.noise,*[r for _,r in coeff],*[q for q,_ in coeff]]))
        grid=subprocess.check_output([HERE/'.lattice'],input=query+'\n',text=True)
        data=' '.join(map(str,[self.delta,self.s,self.ell,self.L,self.den,self.c,self.r,self.holes,len(self.taps),
                             *[x for pair in self.taps for x in pair]]))+'\n'+rows+str(d+1)+' '+grid
        args=[self.n,span,self.mode,pow(self.I,-1,1<<self.n),pow(self.J,-1,1<<self.n),self.G,matrix,target,'hull' if hull else 'plain']
        call=[HERE/'.reporter',*map(str,args)]
        if stream:subprocess.run(call,input=data,text=True,check=True);return
        return subprocess.check_output(call,input=data,text=True).strip()

def compile_chart(n,kind,I,J,G,delta,ell=0,*,s=0,L=0,d=1,c=0,r=1,holes=0,taps=(),merge=None):
    if kind in ('scalar','retained') and d<0: d,c,r=-d,-c,-r
    if not 12<=n<=64 or not 0<=delta<n or not (I&J&1):
        raise ValueError("word width, unit, or top cut")
    a,b=(30*n+32)//64,(27*n+32)//64
    h=n-2*b; B=1<<b; P=B*B; top=n-delta
    if max(abs(d),abs(c),abs(r),*(abs(v) for _,v in taps),0)>=1<<61:
        raise ValueError("native signed coefficient exceeds 60 magnitude bits")
    W=2*mask(n-a);rays={}
    def ray(q,radius):
        if radius:rays[q]=rays.get(q,0)+radius
    if kind in ('scalar','phase'):
        if not 0<=s<=top or not 0<=ell<=top-s or not 0<=L<=top-s: raise ValueError("window")
        if kind=='scalar':
            if d<=0 or d%2==0 or (d*J-r)%(1<<(top-s)): raise ValueError("scalar certificate")
            holes=band(top,delta)|band(s,ell)
            pre=band(top,delta)|band(s,L)
        else:
            if not taps or taps[0][0]!=0 or any(not 0<=j<n for j,v in taps): raise ValueError("tap offsets")
            d=taps[0][1];coef=sum(v<<j for j,v in taps)
            if not (d&r&1) or (coef*J-r)%(1<<(top-s)): raise ValueError("phase certificate")
            if not 0<=holes<1<<n or holes&mask(s) or (holes>>top)!=mask(delta):raise ValueError("phase mask")
            if sum(abs(v) for _,v in taps)+abs(r)>=(1<<61):raise ValueError("native carry bound")
            pre=holes
        if not 0<holes.bit_count()<n:raise ValueError("raw hole count")
        for pos,w in segments(close(pre,b)):ray(I<<pos,mask(w))
        return Chart(n,kind,delta,s,ell,L,d,c,r,holes,tuple(taps),I,J,G,W,rays,n)
    independent=kind=='independent'
    if kind not in ('independent','retained') or not 0<ell<=b or not 0<=delta<=h:
        raise ValueError("two-limb chart")
    s=h-delta;U=mask(ell)
    if independent:
        if (r+B*c-J)%P:raise ValueError("two-digit expansion")
        d=1;qmax=(abs(r)*U+B-1)//B
        spread=max(abs(r)*U,(abs(r)+abs(c))*U+qmax)
        absorbed=U;upper=c
    else:
        if d<=0 or d%2==0 or ((d+B*c)*J-r)%P:raise ValueError("two-limb certificate")
        Z=U//d
        T=max(abs((v-c*z)//d) for v in (0,U) for z in (0,Z))
        qmax=(abs(r)*Z+B-1)//B
        spread=max(abs(r)*Z,abs(r)*T+qmax)
        absorbed=2*T;upper=r
    L=min(b,max(delta,(max(1,spread)-1).bit_length()))
    holes=band(top,delta)|band(s,ell)|band(s+b,ell)
    radmain=mask(L)
    if merge:
        quotient,tilt=merge
        if quotient<=0:raise ValueError("positive joint denominator")
        E=center(I*(quotient*B*upper-tilt),P);steps=absorbed//quotient
        radmain+=abs(tilt)*steps;W+=abs(E)*(steps<<s)
        ray(I*upper<<(s+b),min(quotient-1,absorbed))
    else:ray(I*upper<<(s+b),absorbed)
    if independent:ray(I*r<<(s+b),U)
    ray(I<<s,radmain);ray(I,mask(max(0,s+L-b)));ray(I<<(s+b),2*(qmax+mask(delta)))
    return Chart(n,kind,delta,s,ell,L,d,c,r,holes,(),I,J,G,W,rays,top)

def build(n,kind):
    b=(27*n+32)//64
    N=1<<n; B=1<<b; h=n-2*b
    rng=random.Random(1827101+n*19+len(kind))
    I=rng.getrandbits(n)|1; G=rng.getrandbits(n)
    delta=max(1,min(h,n//12)); ell=max(2,n//10)
    if kind in ('scalar','baseline','prod-rational'):
        if kind=='scalar':
            d=3 if n%2 else 5; r=7 if n%2 else -3
            ell=max(2,n//11); L=max(1,ell+1-(n%3)); s=n-delta-b
            J=(r*pow(d,-1,B))%B|(rng.getrandbits(n-b)<<b)
        else:
            I,J=pow(PROD[0],-1,N),pow(PROD[1],-1,N);G=PROD[2]%N
            if kind=='baseline': delta=8; s=n-delta; ell=L=0;d=r=1
            else:
                # A genuine odd scalar relation at the working precision.
                delta,s,ell,L,d,r=4,46,4,6,13,-25
        return compile_chart(n,'scalar',I,J,G,delta,ell,s=s,L=L,d=d,r=r)
    if kind in ('prod-three','prod-four'):
        assert n==64
        I,J,G=pow(PROD[0],-1,N),pow(PROD[1],-1,N),PROD[2]
        delta=1;s=h-delta
        taps,r=(((0,683),(18,2007),(36,-4924)),-7615) if kind=='prod-three' else (((0,11),(13,-547),(27,277),(40,-154)),609)
        assert (J*sum(v<<j for j,v in taps)-r)%(B*B)==0
        ell=4;holes=band(n-delta,delta)|band(s,ell)
        return compile_chart(n,'phase',I,J,G,delta,ell,s=s,r=r,holes=holes,taps=taps)
    if kind in ('phase-direct','hull-direct'):
        delta=1;p=12 if n==64 else 2*b;s=n-delta-p;step=p//3;ell=min(3,step-1)
        taps=((0,3),(step,1),(2*step,-2));r=5
        J=r*pow(sum(v<<j for j,v in taps),-1,1<<p)%(1<<p)|(rng.getrandbits(n-p)<<p)
        holes=band(n-delta,delta)
        for j in range(0,p,step):holes|=band(s+j,min(ell,p-j))
        return compile_chart(n,'phase',I,J,G,delta,ell,s=s,r=r,holes=holes,taps=taps)
    if kind in ('phase','hull'):
        p=2*b;s=h-delta
        step=max(3,b//2)
        taps=((0,3),(step,-2),(b,1));r=-5
        d=taps[0][1];coef=sum(v<<j for j,v in taps)
        J=r*pow(coef,-1,1<<p)%(1<<p)|(rng.getrandbits(n-p)<<p)
        # One hole exits through a signed carry and also reappears in delayed taps.
        ell=2 if n<32 else 4
        holes=band(n-delta,delta)|band(s,ell)
        return compile_chart(n,'phase',I,J,G,delta,ell,s=s,r=r,holes=holes,taps=taps)
    P=1<<(2*b)
    if n==64: ell,delta=4,1
    d=3 if n%2 else 5;c=(-1 if n%2 else 1)
    r=(5 if n%2 else -7)
    independent=kind in ('independent','jointdigits','jointdigitsquot')
    both=kind in ('joint','jointdigits','jointquot','jointdigitsquot')
    quotient=(3 if n%2 else 4) if kind.endswith('quot') else 1
    tilt=3 if kind.endswith('quot') else 1
    if independent:
        d=1;r=3 if n%2 else -5;c=-5 if n%2 else 7
        if both:
            r=(1<<max(1,14*n//64-1))+1
            c=(1<<max(2,14*n//64-1))+3
            e=(1<<max(1,19*n//64-1))+1
            I=e*pow(quotient*B*c-tilt,-1,P)%P|(rng.getrandbits(n-2*b)<<(2*b))
        J=(r+B*c)%P
    else:
        if kind=='threeshift':
            step=max(1,b//5)
            c=1-(1<<step)
        if both:
            d,c=1,-1
            r=(1<<(max(2,15*n//64)-1)) + (3 if n%2 else 1)
            e=(1<<max(1,18*n//64-1))+1
            I=e*pow(quotient*B*r-tilt,-1,P)%P|(rng.getrandbits(n-2*b)<<(2*b))
        J=r*pow(d+B*c,-1,P)%P
    J|=rng.getrandbits(n-2*b)<<(2*b)
    return compile_chart(n,'independent' if independent else 'retained',I,J,G,delta,ell,d=d,c=c,r=r,merge=(quotient,tilt) if both else None)

KINDS=('scalar','retained','threeshift','independent','joint','phase','hull')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--quick',action='store_true')
    parser.add_argument('--widths',nargs='+',type=int);parser.add_argument('--kinds',nargs='+',default=KINDS)
    parser.add_argument('--out',type=Path);args=parser.parse_args()
    widths=args.widths or ([12] if args.quick else [*range(12,25),64])
    output=io.StringIO();w=csv.writer(output,lineterminator='\n')
    w.writerow(('method','matrix','target','n','span','raw_bits','shared_bits','reference_points','records','physical_checks','solutions'))
    for n in widths:
        for j,kind in enumerate(args.kinds):
            c=build(n,kind)
            matrix=('dense','singular','shared','dense')[(n+j)%4]
            target='uniform' if (n+j)%4==1 else 'plant'
            if n==64: target='plant'
            span=n if n<64 else max(15,2*c.holes.bit_count()+1)
            row=c.run(span,matrix,target,kind in ('hull','hull-direct','prod-three','prod-four'))
            w.writerow((kind,matrix,target,*row.split(',')))
    if args.out: args.out.write_text(output.getvalue())
    else: print(output.getvalue(),end='')
if __name__=='__main__': main()
