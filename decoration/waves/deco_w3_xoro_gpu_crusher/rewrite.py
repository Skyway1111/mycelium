"""Share parity expressions modulo the two fixed output words."""
def optimize(nodes,roots):
    # A signed reference complements a node. Bit zero of the polynomial is
    # the constant 1, bits 1..128 are the two observations.
    output=[None,('zero',)]
    poly=[0,0]
    cost=[0,0]
    single={0:1}
    dyn={}
    products={}
    lookup={}
    def raw(op,xs,f):
        k=op,*xs
        if k in lookup:return lookup[k]
        n=len(output);lookup[k]=n;output.append(k);poly.append(f)
        c=0 if op=='constant' else (1 if op=='bit' else max(cost[abs(x)] for x in xs)+1)
        cost.append(c)
        if f&1:single[f^1]=-n
        else:single[f]=n
        return n
    def obs(f):
        if f&1:return -obs(f^1)
        if not f:return 1
        return raw('constant',(f>>1,),f)
    def ff(k):return poly[abs(k)]^(k<0)
    def xor_direct(a,b):
        f=ff(a)^ff(b)
        k=single.get(f&~1)
        if k is not None:return -k if f&1 else k
        if not f>>129:return obs(f)
        return raw('^',tuple(sorted((a,b))),f)
    def adjust(k,f):
        return xor_direct(k,obs(ff(k)^f)) if ff(k)!=f else k
    def keep(k):
        f=ff(k);d=f>>129
        if d and (d not in dyn or cost[abs(k)]<cost[abs(dyn[d])]):dyn[d]=k
        return k
    def xor(a,b):
        f=ff(a)^ff(b);d=f>>129
        k=single.get(f&~1)
        if k is not None:return -k if f&1 else k
        if not d:return obs(f)
        if d in dyn:return adjust(dyn[d],f)
        ca,cb=cost[abs(a)],cost[abs(b)]
        best=max(ca,cb)+1
        chosen=None
        for left,x in dyn.items():
            right=left^d
            if right<=left:continue
            y=dyn.get(right)
            if y is None:continue
            depth=max(cost[abs(x)],cost[abs(y)])+1+(ff(x)^ff(y)!=f)
            if depth<best:
                best=depth;chosen=x,y
        if chosen:return keep(adjust(xor_direct(*chosen),f))
        return keep(xor_direct(a,b))
    nonce=170
    def AND(a,b):
        nonlocal nonce
        fa,fb=ff(a),ff(b)
        if a==1 or b==1 or a==-b:return 1
        if a==-1 or a==b:return b
        if b==-1:return a
        # Reuse a product even if the source chose the other polarity.
        aa=-a if fa&1 else a
        bb=-b if fb&1 else b
        key=tuple(sorted((ff(aa),ff(bb))))
        if key not in products:
            k=keep(raw('&',tuple(sorted((aa,bb))),1<<nonce));nonce+=1;products[key]=k
        k=products[key]
        if fa&1:k=xor(k,bb)
        if fb&1:k=xor(k,aa)
        return -k if fa&fb&1 else k
    ids={}
    def use(i):
        if i<0:return -use(-i)
        if i in ids:return ids[i]
        op,*xs=nodes[i]
        if op=='zero':k=1
        elif op=='constant':k=obs(xs[0]<<1)
        elif op=='obs':k=obs((xs[0]|(xs[1]<<64))<<1)
        elif op=='bit':k=keep(raw(op,tuple(xs),1<<(129+xs[0])))
        elif op=='^':k=xor(use(xs[0]),use(xs[1]))
        else:k=AND(use(xs[0]),use(xs[1]))
        ids[i]=k
        return k
    out=[use(k) for k in roots]
    return output,out
