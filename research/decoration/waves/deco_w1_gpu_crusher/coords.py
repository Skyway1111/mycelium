import subprocess
from measure import record
from verify import forward, fixed

def jobs():
    for rep in range(2):
        for x,z in [(5,7),(-135789,51233),(42,-18),(5,256),(256,5),(1,4096),(4096,1),(17,0),(0,17),(-512,1024)]:
            dec=forward(1000,x,z)
            methods=['ref120','early','qflex','maskQ','compact','foldFlex','maskFlex','fold','qexact8']
            if x==0: methods+=['zs']
            elif z==0: methods+=['xs']
            elif abs(x&-x)<abs(z&-z): methods+=['xearly']
            else: methods+=['zearly']
            # Every method covers the same world interval; enforce >=2^34 local candidates.
            f=fixed(x,z)
            for m in methods[::(-1 if rep else 1)]:
                if m=='maskFlex' and abs(x)+abs(z)>1000: continue
                if m=='ref120' and f>9: continue # Reference would scan >=2^43 here.
                yield rep,m,128,dec,x,z,0,1<<(34+(f-5 if m=='ref120' else 0))
if __name__=='__main__': record('coords', jobs())
