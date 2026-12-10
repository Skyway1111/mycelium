import collections
G=0x9e3779b97f4a7c15
K1=0xbf58476d1ce4e5b9
def language(n):
    mask=(1<<n)-1
    # The unshifted low digit and digit at bit 30 are independent; the gap supplies both incoming carries.
    for a in range(1<<n):
        for b in range(1<<n):
            l=((a^b)*K1)&mask
            for c in (0,1):
                h=(((a+G)^(b+(G>>30)+c))*K1)&mask
                yield l,h
if __name__=='__main__':
    support=[0]*2048
    for l,h in language(11):support[h]|=1<<l
    with open('carry11.bin','wb') as f:
        for row in support:f.write(row.to_bytes(256,'little'))
    print('11-bit pairs',sum(i.bit_count() for i in support))
    out=open('coarse.inc','w')
    for k in range(5,9):
        keep=(1<<(10-k))-1
        key=lambda y:(y&keep)|((y>>k)&(keep+1))
        rows=[0]*(2*(keep+1))
        for h,vals in enumerate(support):
            while vals:
                v=vals&-vals;vals-=v
                rows[key(h)]|=1<<key(v.bit_length()-1)
        print(k,len(set(rows)),collections.Counter(hex(i) for i in rows),sum(i.bit_count() for i in rows))
        print('template<> struct Coarse<%d>{ static constexpr int count=%d; static constexpr unsigned long long rows[count]={%s}; };'%(k,len(rows),','.join(hex(i)+'ull' for i in rows)),file=out)
