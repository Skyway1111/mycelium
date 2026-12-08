"""Four-list streaming for F2 syndrome × cyclic sum, including arbitrarily long equal runs."""
from bisect import bisect_left, bisect_right
from heapq import merge
from itertools import groupby, islice
from operator import itemgetter

key_of = itemgetter(0,1)


class PairStream:
    def __init__(self,left,right,modulus,counts):
        self.left=left
        self.modulus=modulus
        self.counts=counts
        self.records={}
        for key,value,word,code in right:
            self.records.setdefault(key,[]).append((value,word,code))
        for records in self.records.values():records.sort()
        self.values={key:[r[0] for r in group] for key,group in self.records.items()}
        keys=sorted(self.records)
        def trie(begin,end):
            if end-begin==1:return keys[begin]
            split=(keys[begin]^keys[end-1]).bit_length()-1
            cut=((keys[begin]>>split)|1)<<split
            middle=bisect_left(keys,cut,begin,end)
            return split,trie(begin,middle),trie(middle,end)
        self.tree=trie(0,len(keys)) if keys else None

    def row(self,item):
        key,value,word,code=item
        stack=[self.tree]
        while stack:
            node=stack.pop()
            if isinstance(node,tuple):
                bit,zero,one=node
                stack.extend((zero,one) if (key>>bit)&1 else (one,zero))
                continue
            records=self.records[node]
            cut=bisect_left(self.values[node],self.modulus-value)
            for a,b in ((cut,len(records)),(0,cut)):
                for i in range(a,b):
                    val,w,c=records[i]
                    yield key^node,(value+val)%self.modulus,word^w,code^c

    def stream(self):
        if self.tree is None:return
        for row in merge(*(self.row(item) for item in self.left),key=key_of):
            self.counts[1]+=1
            yield row

    def matches(self,key,value):
        for k,v,w,c in self.left:
            kk=k^key
            vals=self.values.get(kk)
            if vals is None:continue
            target=(value-v)%self.modulus
            hits=self.records[kk]
            for j in range(bisect_left(vals,target),bisect_right(vals,target)):
                _,ww,cc=hits[j]
                yield w^ww,c^cc


def four_join(quarters,target_key,residue,modulus,counts):
    """Each record is (binary key, modular key, word, lift code)."""
    if not all(quarters):return
    a,b,c,d=quarters
    c=[(k^target_key,(residue-v)%modulus,w,l) for k,v,w,l in c]
    d=[(k,-v%modulus,w,l) for k,v,w,l in d]
    first=PairStream(a,b,modulus,counts)
    second=PairStream(c,d,modulus,counts)
    ls=groupby(first.stream(),key_of);rs=groupby(second.stream(),key_of)
    L=next(ls,None);R=next(rs,None)
    size=max(map(len,quarters))
    while L is not None and R is not None:
        if L[0]<R[0]:L=next(ls,None);continue
        if R[0]<L[0]:R=next(rs,None);continue
        key,rows=L
        chunk=list(islice(rows,size))
        if len(chunk)<size:
            for _,_,w,c0 in R[1]:
                for _,_,v,c1 in chunk:yield w^v,c0^c1
        else:
            while chunk:
                for w,c0 in second.matches(*key):
                    for _,_,v,c1 in chunk:yield w^v,c0^c1
                chunk=list(islice(rows,size))
        L=next(ls,None);R=next(rs,None)
