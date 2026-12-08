"""Maximum allowed lower edge count in the two-pass-labeled local cover."""
import sys

def threshold(L,k):
    m,h=1<<(k+1),1<<(L-k)
    lo,hi=0,m*m+1
    while lo+1<hi:
        e=(lo+hi)//2
        if 8*(m+e)**3*(m*m+h*e)**2<m**7*h*h:lo=e
        else:hi=e
    return lo

if __name__=='__main__':
    for L in range(6,int(sys.argv[1])+1):print(*(threshold(L,k) for k in range(1,L-1)))
