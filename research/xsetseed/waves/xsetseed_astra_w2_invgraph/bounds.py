import json
from scales import K
def intersect(a,b):
    out=[]
    i=j=0
    while i<len(a) and j<len(b):
        l=max(a[i][0],b[j][0]);h=min(a[i][1],b[j][1])
        if l<=h: out.append((l,h))
        if a[i][1]<b[j][1]:i+=1
        else:j+=1
    return out
def bound(k,qs,bins):
    n=64;m=1<<(n-k);limit=2*((1<<34)-1);i1=pow(K,-1,1<<n)
    allowed=[(0,m-1)];details=[]
    for q in qs:
        correction=((1<<k)-1)*sum(min((q*i1<<s)%m,(-q*i1<<s)%m) for s in (n-k-27,n-k-54))
        eps=0 if bins==0 else m//bins+8*(m>>32)
        r=q*limit+2*correction+eps
        if r<m//2:
            intervals=[(max(0,-((r-j*m)//q)),min(m-1,(j*m+r)//q)) for j in range(q+1)]
            allowed=intersect(allowed,[(lo,hi) for lo,hi in intervals if lo<=hi])
        count=sum(h-l+1 for l,h in allowed)
        details.append(dict(q=q,radius=q*limit+correction,expanded_radius=r,residues=count,modulus=m,expected_leaves=count*(1<<k),fraction=count/m))
    return details
print(json.dumps({'single_exact_k3':bound(3,[15289],0),'warp55':bound(5,[15289,289426,12738],32)},indent=2))
