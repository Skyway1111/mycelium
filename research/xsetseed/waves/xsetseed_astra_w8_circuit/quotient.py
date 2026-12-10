"""Audit the exact support on the first six short quotient keys in the Wave 7 census."""
import sys
from array import array
from carry import feasible

def inspect(n):
    dims={16:(4096,16),20:(16384,16),24:(262144,64),28:(1048576,64)}
    B,C=dims[n]
    for name in ['seed','cover']:
        found=set()
        with open(name+'.bin','rb') as f:
            for offset in range(0,B,1024):
                rows=array('H')
                rows.fromfile(f,min(1024,B-offset)*C)
                for i in range(0,len(rows),C):
                    found.add(sum((rows[i+j]>0)<<j for j in range(6)))
            assert not f.read(1)
        result=feasible(found,6)
        print(n,name,len(found),int(result),','.join(map(str,sorted(found))))
        assert not result
if __name__=='__main__': inspect(int(sys.argv[1]))
