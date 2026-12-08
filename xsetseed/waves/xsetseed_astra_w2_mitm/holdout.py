from spectra import *
import math
def run():
    m,words=stern_model();rows=[];N=1<<20
    for mode in ['u','y','w','xH']:
        r=json.loads((ROOT/f'spectral_64_{mode}.jsonl').read_text())
        V,W=r['row_basis'],r['col_basis'];dirs=V+W
        # For each fitted input character choose the canonical free-zero completion.
        columns=[sum(((v>>i)&1)<<j for j,v in enumerate(dirs)) for i in range(64)]
        fits=[]
        for a,dc,i,j,fit,sv,di,dj,df in r['data']:
            inp=solve(columns,i|(j<<len(V)));delta=apply(dirs,di|(dj<<len(V)))
            fits.append([a,inp,delta,0,0,0])
        prng=np.random.default_rng(136400+len(mode))
        for start in range(0,N,1<<16):
            z=prng.bit_generator.random_raw(1<<16);y=syndrome(m,z,mode)
            for v in fits:
                a,im,delta=v[:3]
                def counts(word):return len(word)-2*int(np.count_nonzero(np.bitwise_count(word)&1))
                v[3]+=counts(y&a);v[4]+=counts((y&a)^(z&im))
            for delta in set(v[2] for v in fits):
                dif=y^syndrome(m,z^delta,mode)
                for v in fits:
                    if v[2]==delta:v[5]+=counts(dif&v[0])
        rows.append(dict(n=64,where=mode,N=N,columns=['output','input_mask','input_delta','dc','walsh','differential'],masks=fits))
    dump('holdout.jsonl',rows)
if __name__=='__main__':run()
