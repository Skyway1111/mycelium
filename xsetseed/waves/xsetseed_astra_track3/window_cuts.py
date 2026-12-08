from allcuts import *
lib.window_min.argtypes=[c_void_p,c_int]
def go(n,a,counts):
    s=syndrome(Mixer(n),np.arange(1<<n,dtype=U),rows(n)); diff=s^s[len(s)//3]
    t=np.arange(1<<(2*a),dtype=np.uint32)
    data=[]
    for c in counts:
        minima=[]
        for first in range(n):
            ix=np.zeros(t.shape,np.uint32)
            for b in range(2*a):ix|=((t>>b)&1)<<((b+first)%n)
            f=((diff[ix]&((1<<c)-1))==0).astype(np.uint8)
            minima.append(lib.window_min(f.ctypes.data,a))
        data.append(dict(n=n,c=c,cyclic_window=2*a,min_rank_by_window=minima,
                         certified_all_order_minimum_lower=min(minima)))
        save('window_'+str(n),data);print(c,min(minima),flush=True)
if __name__=='__main__':
    n,a,*cs=map(int,sys.argv[1:]);go(n,a,cs)

