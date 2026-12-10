from common import *
from flint import nmod_mat, fmpz_mat
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import structural_rank
from scipy.linalg import svdvals
import argparse, math

def rmod(a,p):
    if p==2 and np.all(np.abs(a)==1):
        return 1
    return int(nmod_mat((a%p).astype(int).tolist(),p).rank())

def exact_rank(a, modular=None):
    # Duplicate rows and columns preserve rank and substantially shrink sparse filters.
    z=np.unique(a,axis=0)
    z=np.unique(z,axis=1)
    z=z[np.any(z,axis=1)][:,np.any(z,axis=0)]
    if not z.size: return 0
    cap=int(structural_rank(csr_matrix(z)))
    lower=max(modular.values()) if modular else 0
    if lower<cap: lower=max(lower,rmod(z.astype(np.int32),65521))
    if lower==cap: return cap
    return int(fmpz_mat(z.astype(int).tolist()).rank())

def test_matrix(a, full=True):
    a=a.astype(np.int32)
    modular={p:rmod(a,p) for p in (2,3,5,17,257)}
    singular=svdvals(a.astype(float),check_finite=False)
    return dict(shape=list(a.shape),nonzero=int(np.count_nonzero(a)),Q=exact_rank(a,modular),
                Fp=modular,**metrics(singular),sv=singular.tolist() if full else None)

def experiments(n,k,coords):
    m=Mixer(n)
    q=1<<(k//2)
    masks=rows(n)
    rng=random.Random(BASE+n+k)
    out=[]
    for coord in coords:
        for order in (['crt'] if coord=='crt' else ['contiguous','stride','shuffle']):
            bits=list(range(k))
            if order=='stride': bits=bits[::2]+bits[1::2]
            if order=='shuffle': rng.shuffle(bits)
            if order=='crt':
                # CRT on [0, q^2-1), coprime odd factors q-1, q+1.
                aa,bb=q-1,q+1
                i,j=np.ogrid[:aa,:bb]
                z=(i+aa*((j-i)*pow(aa,-1,bb)%bb)).astype(U)
            else:
                z=rearrange(np.arange(1<<k,dtype=U),bits).reshape(q,q)
            # When n=64 take a fixed high-coordinate word, low k bits free.
            base=U(0xA420BF513E8425FE & (((1<<n)-1)^((1<<k)-1)))
            u=m.raw(z|base,coord)
            s=syndrome(m,u,masks)
            target=int(s.ravel()[len(s.ravel())//3])
            sign=(1-2*(s&1).astype(np.int8))
            record=dict(n=n,k=k,coord=coord,order=order,lsb_first=bits,base=hex(int(base)),target=hex(target),sign=test_matrix(sign))
            record['indicators']={str(c):test_matrix(((s^U(target))&U((1<<c)-1))==0) for c in sorted(set([1,4,8,n]))}
            out.append(record)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--quick',action='store_true')
    args=ap.parse_args()
    configs=[(8,8,['u','crt'])] if args.quick else [(8,8,['u','v','y','w','x','crt']),(12,12,['u','v','y','w','x','crt']),(16,16,['u','v','y','w','x','crt']),(20,20,['u']),(64,16,['u','v','y','w','x','crt'])]
    for n,k,coords in configs:
        out=experiments(n,k,coords)
        save('spectra_'+str(n),out)
        print(n,len(out),flush=True)

