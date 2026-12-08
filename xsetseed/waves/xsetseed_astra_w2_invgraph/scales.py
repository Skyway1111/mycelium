import json
G=0x9e3779b97f4a7c15
K=0xbf58476d1ce4e5b9
def choose(n,k):
    a=(30*n+32)//64
    b=(27*n+32)//64
    m=1<<(n-k)
    inv=pow(K,-1,1<<n)
    # Each shifted top window may be clipped at bit zero.
    terms=[(max(0,n-k-i*b), min(k,n-i*b)) for i in range(1,(n-1)//b+1) if n-i*b>0]
    bound=2*((1<<(n-a))-1)
    best=m
    bestq=1
    for q in range(1, min(1<<22,m//bound+1)):
        if q*bound>=best: break
        radius=q*bound
        for pos,bits in terms:
            v=(q*inv<<pos)%m
            radius+=((1<<bits)-1)*min(v,m-v)
        if radius<best: best,bestq=radius,q
    return bestq,best, min(1,(2*best+1)/m)
if __name__=='__main__':
    for n in (12,16,20,24,28,32,64):
        print(n,[choose(n,k) for k in range(1,min(10,n//4)+1)])
