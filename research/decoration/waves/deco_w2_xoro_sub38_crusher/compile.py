"""Compile affine deduction, projected gate conflicts and one-bit lookahead to C++."""
import argparse
from circuit import Basis, HERE, setup, bitids

class Compiler:
    def __init__(self, packed, order, look):
        self.packed, self.look = packed, look
        self.dim, equations, self.forms, self.names, self.gates = setup(packed)
        self.order = order
        self.basis = Basis()
        for row,obs in equations:
            self.basis.add(row,obs)
        self.atoms = 256 + len(order)
        self.code = [[] for _ in range(len(order)+1)]
        self.cache = {}
        self.constants = {}
        self.checks = set()
        self.ids = self.atoms
        self.depth = 0
        self.proj = {}
        self.obs = (1<<256)-1

    def op(self, op, a, b=None):
        if b is not None and b<a: a,b=b,a
        key=op,a,b
        if key not in self.cache:
            self.cache[key]=self.ids
            self.ids+=1
            self.code[self.depth].append(f'v[{self.cache[key]}] = '+(f'~v[{a}]' if b is None else f'v[{a}] {op} v[{b}]')+';')
        return self.cache[key]

    def value(self, expr):
        labels=expr & self.obs
        if labels not in self.constants:
            self.constants[labels]=self.ids
            self.ids+=1
        vals=[]
        if labels: vals.append(self.constants[labels])
        group=None
        for i in bitids(expr & ~self.obs):
            block=i//8
            x=i if i<256+len(self.order) else self.nonlin[i]
            if block==group: vals[-1]=self.op('^',vals[-1],x)
            else: vals.append(x)
            group=block
        while len(vals)>1:
            vals=[self.op('^',vals[j],vals[j+1]) if j+1<len(vals) else vals[j] for j in range(0,len(vals),2)]
        return vals[0] if vals else self.constants[0]

    def projections(self):
        def canonical(x):
            val=0
            while x:
                b=x.bit_length()
                if b in piv:
                    y,v=piv[b]
                    x^=y;val^=v
                else:
                    h=1<<(b-1)
                    r,v=cache_reduce(x^h)
                    return r^h,val^v
            return 0,val
        from functools import lru_cache
        piv=self.basis.piv
        cache_reduce=lru_cache(None)(canonical)
        return [cache_reduce(r) for r in self.forms]

    def reject(self, mask):
        if mask not in self.checks:
            self.checks.add(mask)
            self.code[self.depth].append(f'if (prune) live &= ~v[{mask}];')

    def fail_mask(self, x):
        # Jointly project all four permitted (u,v,u*v) points onto known rows.
        # At rank two, one point is missing (or none for the input projection).
        known=[(i+1,val) for i,(r,val) in enumerate(x) if not r]
        if len(known)<3: return None
        (i,a),(j,b)=known[:2]
        vals={(((i&t).bit_count()&1),((j&t).bit_count()&1)) for t in (0,1,2,7)}
        if len(vals)==4: return None
        (u,v),=set(((0,0),(1,0),(0,1),(1,1)))-vals
        l,r=self.value(a),self.value(b)
        return self.op('&', l if u else self.op('~',l),r if v else self.op('~',r))

    def close(self):
        while True:
            changed=False
            for k,g in enumerate(self.gates):
                if k in self.finished: continue
                u,v,w=[self.basis.reduce(self.forms[g[i]]) for i in (0,1,3)]
                if u[0] or v[0]:continue
                prod=self.op('&',self.value(u[1]),self.value(v[1]))
                if w[0]:
                    self.nonlin[self.atoms]=prod
                    self.basis.add(self.forms[g[3]],1<<self.atoms)
                    self.atoms+=1
                    changed=True
                else:
                    self.reject(self.op('^',prod,self.value(w[1])))
                self.finished.add(k)
            if not changed: break

    def propagate(self,rows):
        # Unroll implications between the seven parity coordinates of an AND.
        # Each mask marks the lanes in which a residual parity has a forced value.
        # Exchange messages only on parities used by another gate.
        views=[]
        uses={}
        for k,g in enumerate(self.gates):
            if k in self.finished:continue
            view=[rows[i] for i in g]
            views.append(view)
            for r in {r for r,_ in view if r}:uses[r]=uses.get(r,0)+1
        zero=self.value(0)
        ones=self.op('~',zero)
        implications={}
        for j in range(1,8):
            for b in (0,1):
                points=[t for t in (0,1,2,7) if ((j&t).bit_count()&1)==b]
                implications[j-1,b]=[(k-1,((k&points[0]).bit_count()&1)) for k in range(1,8)
                    if k!=j and len({(k&t).bit_count()&1 for t in points})==1]
        forced={(0,0):ones}
        frontier=forced.copy()
        for turn in range(self.look):
            terms={}
            active={r for r,b in frontier}
            for view in views:
                if all(r not in active for r,v in view):continue
                for j,(r,phase) in enumerate(view):
                    if r not in active:continue
                    for rb in (0,1):
                        mask=frontier.get((r,rb))
                        if mask is None:continue
                        for b in (0,1):
                            if not phase and b!=rb:continue
                            gate=self.value(phase)
                            gate=gate if rb^b else self.op('~',gate)
                            valid=mask if not phase else gate if mask==ones else self.op('&',mask,gate)
                            for k,c in implications[j,b]:
                                dest,offset=view[k]
                                if dest==r:continue
                                if dest and uses[dest]<2:continue
                                for v in (0,1):
                                    if not offset and c!=v:continue
                                    if not dest and v==0:continue
                                    sig=valid
                                    if offset:
                                        p=self.value(offset)
                                        sig=self.op('&',valid,p if c^v else self.op('~',p))
                                    terms.setdefault((dest,v),set()).add(sig)
            frontier={}
            for key,group in terms.items():
                old=forced.get(key)
                group.discard(old)
                if not group:continue
                vals=sorted(group)
                while len(vals)>1:
                    vals=[self.op('|',vals[j],vals[j+1]) if j+1<len(vals) else vals[j] for j in range(0,len(vals),2)]
                f=vals[0];frontier[key]=f
                forced[key]=f if old is None else self.op('|',old,f)
            for r in {r for r,b in frontier}:
                a,b=forced.get((r,0)),forced.get((r,1))
                if a is not None and b is not None:self.reject(b if r==0 else self.op('&',a,b))
            if not frontier:break

    def stage(self):
        self.close()
        rows=self.projections()
        if self.look>1:
            self.propagate(rows)
        demands={}
        for k,g in enumerate(self.gates):
            if k in self.finished: continue
            view=[rows[i] for i in g]
            fail=self.fail_mask(view)
            if fail is not None:self.reject(fail)
            if not self.look:continue
            # Project each gate onto one shared unresolved parity, in addition
            # to its known projections. Reject if two gates demand opposite bits.
            known=[(j+1,val) for j,(row,val) in enumerate(view) if not row]
            if not known:continue
            for residue in {r for r,_ in view if r}:
                j,phase=next((j+1,v) for j,(r,v) in enumerate(view) if r==residue)
                demands.setdefault(residue,[]).append((k,j,phase,known))
        for group in demands.values():
            if len(group)<2:continue
            forbid=[None,None]
            for k,j,phase,known in group:
                sig=[]
                # Each half of the table gives the projected forbidden points
                # conditional on the unresolved parity (including its phase).
                for val in (0,1):
                    points=[t for t in (0,1,2,7) if ((j&t).bit_count()&1)==val]
                    col=[]
                    for coord,rhs in known[:2]:
                        opts={(coord&t).bit_count()&1 for t in points}
                        if len(opts)==1:
                            bit=self.value(rhs)
                            col.append(bit if opts=={0} else self.op('~',bit))
                    if len(known)>=3 and len(points)>1:
                        # All three rank-two projections may carry information.
                        coord,rhs=known[2]
                        opts={(coord&t).bit_count()&1 for t in points}
                        if len(opts)==1:
                            bit=self.value(rhs)
                            col.append(bit if opts=={0} else self.op('~',bit))
                    if not col: sig.append(None)
                    else:
                        z=col[0]
                        for v in col[1:]:z=self.op('|',z,v)
                        sig.append(z)
                if sig==[None,None]:continue
                phase=self.value(phase)
                for t in (0,1):
                    parts=[]
                    for v,cond in enumerate(sig):
                        if cond is not None:
                            parts.append(self.op('&',cond,phase if v^t else self.op('~',phase)))
                    if not parts:continue
                    f=parts[0] if len(parts)==1 else self.op('|',*parts)
                    forbid[t]=f if forbid[t] is None else self.op('|',forbid[t],f)
            if all(v is not None for v in forbid):self.reject(self.op('&',*forbid))

    def build(self,dst):
        self.nonlin={};self.finished=set()
        self.stage()
        for d,idx in enumerate(self.order,1):
            self.depth=d
            r,x=self.basis.add(self.forms[idx],1<<(255+d))
            if not r:self.reject(self.value(x))
            self.stage()
        assert len(self.basis.piv)==self.dim
        state=[]
        for j in range(128):
            r,v=self.basis.reduce(1<<j)
            assert not r
            state.append(self.value(v))
        # Remove operations whose only consumers disappeared after projection.
        needed=set(state)
        import re
        for block in reversed(self.code):
            keep=[]
            for line in reversed(block):
                nums=list(map(int,re.findall(r'v\[(\d+)\]',line)))
                if line.startswith('if') or nums[0] in needed:
                    keep.append(line)
                    needed.update(nums if line.startswith('if') else nums[1:])
            block[:]=reversed(keep)
        # Issue the cheapest reachable conflict before preparing values for
        # later stages. Most bad branches exit after just a few predicates.
        for block in self.code:
            ops={};deps={};checks=[]
            for line in block:
                nums=list(map(int,re.findall(r'v\[(\d+)\]',line)))
                if line.startswith('if'):checks.append((nums[0],line))
                else:ops[nums[0]]=line;deps[nums[0]]=nums[1:]
            @__import__('functools').lru_cache(None)
            def cone(x):
                if x not in ops:return frozenset()
                result={x}
                for y in deps[x]:result.update(cone(y))
                return frozenset(result)
            done=set();block.clear()
            def issue(x):
                if x in ops and x not in done:
                    for y in deps[x]:issue(y)
                    block.append(ops[x]);done.add(x)
            while checks:
                j=min(range(len(checks)),key=lambda j:len(cone(checks[j][0])-done))
                x,line=checks.pop(j);issue(x);block.append(line)
            for x in ops:issue(x)
        # Only values crossing a recursive call need a persistent slot.
        # Stage-local expressions can stay in SIMD registers.
        owner={};consumers={}
        for depth,block in enumerate(self.code):
            for line in block:
                ids=list(map(int,re.findall(r'v\[(\d+)\]',line)))
                if not line.startswith('if'):
                    owner[ids[0]]=depth
                    ids=ids[1:]
                for v in ids:consumers[v]=max(consumers.get(v,-1),depth)
        for v in state:consumers[v]=len(self.code)
        persistent=set(i for i in consumers if owner.get(i,-1)!=consumers[i])
        fixed=256+len(self.order)
        slots={i:i for i in range(fixed)}
        for i in sorted(persistent):
            if i not in slots:slots[i]=len(slots)
        def ref(i):
            return f'v[{slots[i]}]' if i in slots else f't{i}'
        def render(line):
            lhs=re.match(r'v\[(\d+)\] = ',line)
            line=re.sub(r'v\[(\d+)\]',lambda m:ref(int(m[1])),line)
            return ('const Slice ' if lhs and int(lhs[1]) not in slots else '')+line
        with open(dst,'w') as f:
            def out(s): print(s,file=f)
            out(f'static constexpr int width={len(self.order)}, slots={len(slots)};')
            out('static constexpr uint64_t coordinates[][10]={')
            for i in self.order:
                r=self.forms[i]
                out('{'+','.join(hex((r>>(64*k))&((1<<64)-1))+'ULL' for k in range(10))+'},')
            out('};')
            out('void initialize() {')
            for mask,idx in self.constants.items():
                if idx not in needed:continue
                expr=' ^ '.join(f'std::popcount(out[{j}] & {hex((mask>>(64*j)) & ((1<<64)-1))}ULL)' for j in range(4) if (mask>>(64*j)) & ((1<<64)-1))
                out(f'{ref(idx)} = -uint64_t(({expr or "0"}) & 1);')
            out('}')
            out('void recover(Slice mask){ for(int block=0;block<Slice::blocks;block++){ auto live=mask.w[block]; while(live){int lane=std::countr_zero(live);live &= live-1; uint64_t s[2]{};')
            for i,x in enumerate(state):out(f's[{i//64}] |= (({ref(x)}.w[block] >> lane) & 1) << {i%64};')
            out('accept(s[0],s[1],block,lane); }}}')
            for d in reversed(range(len(self.code))):
                out(f'void stage{d}(Slice live) {{')
                out(f'count[{d}] += live.count() >> shift[{d}];')
                lines=self.code[d]
                for n,line in enumerate(lines):
                    out(render(line))
                    if line.startswith('if') and (n+1==len(lines) or not lines[n+1].startswith('if')):out('if (!live) return;')
                if d==len(self.order):out('recover(live);')
                else:
                    out(f'if (kind[{d}] != 2) {{ v[{256+d}]=pattern[{d}]; stage{d+1}(live); }}')
                    out(f'else {{v[{256+d}]=0; stage{d+1}(live); v[{256+d}]=~uint64_t(0); stage{d+1}(live);}}')
                out('}')
        print(dst,len(self.checks),'conflict checks',len(slots),'persistent slots')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('prefix',choices=['full','packed'])
    ap.add_argument('order')
    ap.add_argument('--look',type=int,nargs='?',const=1,default=0)
    args=ap.parse_args()
    order=list(map(int,open(args.order).read().split()))
    Compiler(args.prefix=='packed',order,args.look).build(args.prefix+'.inc')
