"""Exact single-block dual for the normalized joint-constant relation at L=5."""
def audit(limit=5):
    downsets=[0,1]
    for length in range(1,limit+1):
        half=1<<(length-1);size=2*half
        downsets=[a|(b<<half) for a in downsets for b in downsets if b&~a==0]
        for A in downsets:
            if not A:continue
            mass=sorted([((A>>y)&1)+sum((A>>(y^(1<<i)))&1 for i in range(length))
                         for y in range(size)],reverse=True)
            total=0
            for k,w in enumerate(mass,1):
                total+=w
                assert total**8*size**2<=(length+1)**8*(A.bit_count()*k)**5
        print(length,len(downsets),'optimum=1')
if __name__=='__main__':audit()
