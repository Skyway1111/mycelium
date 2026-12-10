"""Audit the physical and boundary-free graphs and their common-neighbor spans."""
import json
def rows(b,h,free):
    m=(1<<b)-1
    diffs={y^((y+h+c)&m) for y in range(m+1) for c in range(1+free)}
    return diffs

def run(b):
    h=sum(1<<i for i in range(0,b,2));m=(1<<b)-1
    shifts={z for z in range(m+1) if not ((z^m)&((z^m)>>1))}
    assert rows(b,h,True)==shifts and rows(b,h,False)=={z for z in shifts if z&1}
    # Hamming weights on the true first bit and its continuation are fixed exactly.
    return dict(B=b,h=h,boundary_free_differences=len(shifts),fixed_differences=len(rows(b,h,False)))
def quotient_span(q,s,h):
    basis={}
    for top in range(0,1<<q,1<<s):
        ds=[y^((y+h)% (1<<q)) for y in range(top,top+(1<<s))]
        for d in ds:
            z=d^ds[0]
            while z and z.bit_length() in basis:z^=basis[z.bit_length()]
            if z:basis[z.bit_length()]=z
    return len(basis)
if __name__=='__main__':
    cases=0
    for q in range(2,10):
        for s in range(1,q):
            for h in range(1,1<<q,2):
                assert quotient_span(q,s,h)==q-1
                cases+=1
    print(json.dumps(dict(carry=[run(b) for b in range(1,17)],quotient_span_cases=cases)))
