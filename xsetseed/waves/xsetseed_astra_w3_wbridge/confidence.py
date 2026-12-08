"""Importance-sampled independent sections with a deterministic per-section upper bound."""
from language import Language,K1
from native import chain
from bisect import bisect_right
from itertools import accumulate
import subprocess,random,math,csv,json,sys
def pdep(x,s):
    out=0
    while s:
        bit=s&-s;s-=bit
        if x&1:out|=bit
        x>>=1
    return out
def pext(x,s):
    out=0;i=0
    while s:
        bit=s&-s;s-=bit
        if x&bit:out|=1<<i
        i+=1
    return out
def sample(reps):
    S=chain(32);bottom=(1<<11)-1
    lang=Language(64,11,11);degree=[0]*2048
    for l,r in lang.words():degree[l]+=1
    cum=list(accumulate(degree));assert cum[-1]==387216
    rng=random.Random(2300116)
    proc=subprocess.Popen(['./native_ext','64'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    with open('confidence.csv','w',buffering=1) as out:
        out.write('anchor,tag,low_y,degree,occupied,keep,normalized\n')
        for _ in range(reps):
            l=bisect_right(cum,rng.randrange(cum[-1]));up=pdep(rng.getrandbits(21),S&~bottom)
            w=up|((l^(up>>27)^(up>>54))&bottom);anchor=pext(w,S)
            keep=18;tag=rng.getrandbits(32-keep)
            proc.stdin.write(f'1 {S} {S} {anchor} {keep} {tag}\n');proc.stdin.flush()
            occ=int(proc.stdout.readline().split(',')[8]);cap=degree[l]<<(keep-11)
            assert occ<=cap
            out.write(f'{anchor},{tag},{l},{degree[l]},{occ},{keep},{occ/cap}\n')
    proc.stdin.close();assert proc.wait()==0
def interval(values,alpha):
    # Fixed mixture of valid nonnegative bets; each tail has Type I error <= alpha/2.
    # Fractional Kelly stakes scale to the allowed one-sided boundary at each tested mean.
    stakes=(.05,.1,.2,.4,.6,.8,.95,.995)
    def rejected(m,sense):
        logs=[sum(math.log1p(t*(x-m)/(m if sense==1 else m-1)) for x in values) for t in stakes]
        mx=max(logs)
        return mx+math.log(sum(math.exp(z-mx) for z in logs)/len(logs))>=math.log(2/alpha)
    def edge(sense):
        l,h=1e-8,1-1e-8
        for _ in range(55):
            m=(l+h)/2
            if rejected(m,sense)==(sense==1):l=m
            else:h=m
        return (l+h)/2
    return edge(1),edge(-1)
if __name__=='__main__':
    if len(sys.argv)>1:sample(int(sys.argv[1]))
    x=[float(r['normalized']) for r in csv.DictReader(open('confidence.csv'))]
    scale=387216/4**11;ci=interval(x,.01)
    out=dict(sections=len(x),fraction=scale*sum(x)/len(x),CI99=[scale*z for z in ci])
    open('confidence.json','w').write(json.dumps(out,indent=1)+'\n');print(out)
