"""Minimize the Boolean support diagram and verify its first rejecting prefix."""
from collections import Counter
from pathlib import Path
import json
import struct


def read(width):
    data = Path(f'D{width}.bin').read_bytes()
    n,w,c,k,length = struct.unpack_from('<5Q',data)
    size = 1 << (c-3)
    rows = [data[40+i*size:40+(i+1)*size] for i in range(k)]
    index = data[40+k*size:]
    assert len(index) == length and n == 64 and w == width
    return c,rows,index


def diagram(width):
    cut,rows,index = read(width)
    nodes = [None,None]
    unique = {}
    def branch(bit,left,right):
        if left == right:
            return left
        item = (bit,left,right)
        j = unique.get(item)
        if j is None:
            j = len(nodes)
            unique[item] = j
            nodes.append(item)
        return j
    roots = {}
    for rowid in set(index):
        # Intern complete eight-entry chunks first so repeated byte values cost once.
        bytes_used = set(rows[rowid])
        byte_roots = {}
        for v in bytes_used:
            layer = [(v >> i)&1 for i in range(8)]
            for i in range(3):
                layer = [branch(i,l,r) for l,r in zip(layer[::2],layer[1::2])]
            byte_roots[v] = layer[0]
        layer = [byte_roots[v] for v in rows[rowid]]
        for i in range(3,cut):
            layer = [branch(i,l,r) for l,r in zip(layer[::2],layer[1::2])]
        roots[rowid] = layer[0]
    layer = [roots[v] for v in index]
    for i in range(cut,width):
        layer = [branch(i,l,r) for l,r in zip(layer[::2],layer[1::2])]
    root, = layer
    counts = [0,1]
    def cardinality(i, bits):
        level = nodes[i][0]+1 if i>1 else 0
        return counts[i] << (bits-level)
    for bit,l,r in nodes[2:]:
        counts.append(cardinality(l,bit)+cardinality(r,bit))
    def evaluate(x):
        j=root
        while j>1:
            bit,l,r=nodes[j]
            j=r if x>>bit&1 else l
        return j
    if width==32:
        assert set(n[0] for n in nodes[2:])=={0,1,30,31}
        for h in range(4):
            for l in range(4):
                assert evaluate((h<<30)|l)==((h,l) not in {(1,3),(2,1)})
    return dict(width=width,root=root,nodes=nodes,support=cardinality(root,width))


if __name__=='__main__':
    for w in (32,36):
        graph=diagram(w)
        Path(f'diagram{w}.json').write_text(json.dumps(graph,separators=(',',':'))+'\n')
        print(w,len(graph['nodes'])-2,graph['support'])
