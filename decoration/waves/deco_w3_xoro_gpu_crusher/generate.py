"""Select sound, cheap Wave 2 conflicts and generate bit-sliced CUDA."""
from circuit_gpu import read,specialize
import random
import functools

defs,checks,_ = read()
gates,ids = specialize(defs)
checks = [[ids[x] for x in row] for row in checks]
allbits = (1 << 32768)-1
rng = random.Random(5080)
obs = [[rng.getrandbits(32768) for _ in range(64)] for _ in range(2)]
values=[]
for op,*xs in gates:
    if op in ('invalid','zero'):
        v=0
    elif op=='obs':
        v=0
        for out,mask in zip(obs,xs):
            for j,b in enumerate(out):
                if mask>>j & 1:v^=b
    elif op=='bit':
        v=rng.getrandbits(32768)
    else:
        a,b=(values[abs(x)]^(allbits if x<0 else 0) for x in xs)
        v=a&b if op=='&' else a^b
    values.append(v)

@functools.cache
def cone(i):
    op,*xs=gates[i]
    return frozenset([i]).union(*(cone(abs(x)) for x in xs)) if op in ('&','^') else frozenset([i])

def selection():
    live=allbits
    selected=[]
    past=set()
    for d,row in enumerate(checks[:32]):
        candidates=set(row)
        for k in list(candidates):
            if values[abs(k)]==(allbits if k<0 else 0):candidates.remove(k)
        taken=[]
        while candidates:
            def score(k):
                bad=(values[abs(k)]^(allbits if k<0 else 0)) & live
                return bad.bit_count()/(1+len(cone(abs(k))-past))
            k=max(sorted(candidates),key=score)
            bad=(values[abs(k)]^(allbits if k<0 else 0)) & live
            if not bad:break
            past.update(cone(abs(k)))
            taken.append(k)
            live &= ~(values[abs(k)]^(allbits if k<0 else 0))
            candidates.remove(k)
        selected.append(taken)
        print('stage',d,len(taken),len(past),live.bit_count())
    return selected


class Emit:
    def __init__(self, gates, pool):
        self.gates = gates
        self.pool = pool
        self.seen = {}
        self.lines = []

    def use(self, k):
        if k<0:return '~'+self.use(-k)
        if k in self.seen:return self.seen[k]
        op,*xs=self.gates[k]
        if op=='alias':return self.use(xs[0])
        if op=='zero':return '0u'
        if op=='bit':expr=f'q.template bit<{xs[0]}>()'
        elif op in ('obs','constant'):
            mask=xs[0] if op=='constant' else xs[0] | (xs[1]<<64)
            if mask not in self.pool:self.pool[mask]=len(self.pool)
            return f'observed[{self.pool[mask]}]'
        else:expr=f'{self.use(xs[0])} {op} {self.use(xs[1])}'
        name=f'z{k}'
        self.seen[k]=name
        self.lines.append(f'    const unsigned {name} = {expr};')
        return name


def generate(destination, full_frontier):
    from native_circuit import synthesize
    selected=selection()
    native, late, lo, projected=synthesize(projections=True)
    pool={}
    functions=[]
    def func(name, graph, roots, recover=False, substitutions=None):
        emit=Emit(graph,pool)
        if substitutions: emit.seen.update(substitutions)
        for i,k in enumerate(roots):
            x=emit.use(k)
            if recover:emit.lines.append(f'    s[{i//64}] |= (Word({x} & 1u) << {i%64});')
            else:
                emit.lines.append(f'    live &= ~({x});')
                if i%4==3 and i+1<len(roots):emit.lines.append('    if (!live) return 0;')
        body='\n'.join(emit.lines)
        args='Word* s' if recover else 'unsigned live'
        typ='void' if recover else 'unsigned'
        functions.append(f'template<class Q> __device__ __forceinline__ {typ} {name}(Q q, {args}) {{\n'
                         +body+ ('\n}' if recover else '\n    return live;\n}'))
    from learn import train
    live=allbits
    for row in selected[:32]:
        for k in row:live&=~(values[abs(k)]^(allbits if k<0 else 0))
    guess_values=[values[ids['v'+str(256+i)]] for i in range(41)]
    base_live=live
    for d in [31,36]:
        deep,extra,live=train(d,live,obs[0]+obs[1],guess_values,allbits,1500,limit=14)
        func(f'deep{d}',deep,extra)
    from propagate import extend
    strong,rs,_=extend(31,8,base_live,obs[0]+obs[1],guess_values,allbits)
    @functools.cache
    def cone31(k):
        code,*xs=strong[abs(k)]
        return frozenset([abs(k)]).union(*(cone31(x) for x in xs)) if code in ('^','&') else frozenset([abs(k)])
    # Limit register lifetimes in the second 31-bit prefix filter.
    keep=[]; area=set()
    for r in rs:
        more=area|cone31(r)
        if full_frontier or len(more)<=2200:
            keep.append(r);area=more
    print('bounded predicates',len(keep),'of',len(rs),'gates',len(area))
    func('strong31',strong,keep)
    func('prune24',gates,[k for r in selected[:25] for k in r])
    func('prune31',gates,[k for r in selected[25:32] for k in r])
    @functools.cache
    def cost(k):
        op,*xs=native[abs(k)]
        return frozenset([abs(k)]).union(*(cost(x) for x in xs)) if op in ('^','&') else frozenset([abs(k)])
    used=set()
    def cheapest(row,limit):
        keep=[]
        for _ in range(min(limit,len(row))):
            k=min(set(row)-set(keep),key=lambda x:(len(cost(x)-used),x))
            keep.append(k);used.update(cost(k))
        return keep
    @functools.cache
    def sim(k):
        if k<0:return allbits^sim(-k)
        code,*xs=native[k]
        if code=='zero':return 0
        if code=='bit':return guess_values[xs[0]]
        if code=='constant':
            v=0;m=xs[0]
            while m:
                b=m&-m;m^=b
                j=b.bit_length()-1;v^=obs[j//64][j%64]
            return v
        a,b=map(sim,xs)
        return a^b if code=='^' else a&b
    base=cheapest(late[40],4)
    for k in base:live&=~sim(k)
    initial=live.bit_count()
    extra=[]
    while len(extra)<12:
        good=[k for k in projected if sim(k)&live]
        if not good:break
        k=max(good,key=lambda x:(sim(x)&live).bit_count()/(1+len(cost(x)-used)))
        if len(cost(k)-used)>320:break
        extra.append(k);live&=~sim(k);used.update(cost(k))
    print('tail projected',len(projected),'selected',len(extra),'survive',live.bit_count(),'of',initial)
    last=cheapest(late[41],16)
    from rewrite import optimize
    g,rr=optimize(native,base+extra+last)
    cut=len(base)+len(extra)
    def summaries(g,rr,boundary,name,fn,field=''):
        @functools.cache
        def depth(k):
            code,*xs=g[abs(k)]
            if code=='bit':return xs[0]+1
            if code in ('^','&'):return max(depth(x) for x in xs)
            return 0
        @functools.cache
        def work(k):
            code,*xs=g[abs(k)]
            return frozenset([abs(k)]).union(*(work(x) for x in xs)) if code in ('^','&') else frozenset()
        cutset=set()
        def visit(k):
            k=abs(k)
            if k in visited:return
            visited.add(k)
            if depth(k)<=boundary:
                if len(work(k))>=4:cutset.add(k)
                return
            if g[k][0] in ('^','&'):
                for v in g[k][1:]:visit(v)
        visited=set()
        for v in rr:visit(v)
        cuts=sorted(cutset)
        em=Emit(g,pool)
        for i,k in enumerate(cuts):
            x=em.use(k)
            em.lines.append(f'    out.word[{i//32}] |= ({x} & 1u) << {i%32};')
        nwords=(len(cuts)+31)//32
        functions.append(f'struct {name} {{unsigned word[{nwords}];{field}}};')
        functions.append(f'template<class Q> __device__ __forceinline__ {name} {fn}(Q q) {{\n    {name} out{{}};\n'
                         +'\n'.join(em.lines)+'\n    return out;\n}')
        substitutions={k:f'q.template feature<{i}>()' for i,k in enumerate(cuts)}
        print(name,len(cuts),nwords,'words')
        return substitutions
    substitutions=summaries(g,rr,31,'Features','summarize','unsigned live;')
    func('prune40',g,rr[:cut],substitutions=substitutions)
    func('prune41',g,rr[cut:],substitutions=substitutions)
    g,rr=optimize(native,lo)
    substitutions=summaries(g,rr,40,'ColdFeatures','summarize_cold')
    func('recover',g,rr,True,substitutions=substitutions)
    with open(destination,'w') as out:
        print(f'__constant__ unsigned observed[{len(pool)}];',file=out)
        print('constexpr Word observation_masks[][2] = {',file=out)
        for m in pool:print(f'    {{0x{m&((1<<64)-1):x}ULL,0x{m>>64:x}ULL}},',file=out)
        print('};',*functions,sep='\n',file=out)
        from native_circuit import W2,setup
        _,_,forms,_,_=setup(False)
        print('constexpr Word coordinates[][6]={',file=out)
        for v in map(int,(W2/'full.order').read_text().split()):
            z=forms[v]
            print('    {'+','.join(hex((z>>(64*j))&((1<<64)-1))+'ULL' for j in range(6))+'},',file=out)
        print('};',file=out)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='gpu.inc')
    parser.add_argument('--full-frontier',action='store_true')
    args=parser.parse_args()
    generate(args.output,args.full_frontier)
