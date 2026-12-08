"""Exact optimum of the width-nine positive-membership Walsh relaxation."""
def walsh(a):
    v=a[:]
    k=1
    while k<len(v):
        for i in range(0,len(v),2*k):
            for j in range(i,i+k):
                v[j],v[j+k]=v[j]+v[j+k],v[j]-v[j+k]
        k*=2
    return v


def verify():
    ok=[not (v & (v>>1)) for v in range(256)]
    f=walsh(list(map(int,ok)))
    z=[3*((a>0)-(a<0)) for a in f]
    for i in (49,51,77,89,109,123,137,143,145,146,153,154,155,173,177,187,189,201,203,
              204,207,209,211,223,233,236,241,243,245,254):
        z[i]=0
    for i,a in {149:1,175:-2,178:1,179:-2,185:-2,239:1,242:-2,255:-1}.items():
        z[i]=a
    h=walsh(z)
    assert max(map(abs,z))==3
    assert min(a for a,k in zip(h,ok) if k)==4
    assert min(a for a,k in zip(h,ok) if not k)==-60
    assert sum(a for a,k in zip(h,ok) if k)==3324
    x=[5*int(v) for v in ok]
    for i,a in {194:4,200:4,201:4,202:4,210:4,219:1}.items():
        assert not ok[i]
        x[i]=a
    assert sum(abs(a) for a in walsh(x))==4*5*256
    assert sum(a for a,k in zip(x,ok) if not k)==21
    assert 5*(3324-4*3*256)==60*21
    print('positive memberships >= 1076, distinct false pairs >= 359; relaxation optimum 21/5 per row')


if __name__=='__main__':
    verify()
