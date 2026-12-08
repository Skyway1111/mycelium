from common import *
import sys,gzip,math
sys.path.append(str(ROOT.parent/'xsetseed_astra_way1'/'mathdeps'))
from flint import fmpz_poly
def verify(n,where):
    r=json.loads((ROOT/f'spectral_{n}_{where}.jsonl').read_text());vals=sorted(((row[5]**2,row[0]) for row in r['data']),reverse=True)
    largest=vals[0][0];runner=next(v for v,_ in vals if v<largest-1e-8)
    Q=10000;P=math.floor(Q*(largest+runner)/2)
    lo=fmpz_poly([P,1]);winners=[];wp=None;count=0
    with gzip.open(ROOT/f'gram_{n}_{where}.jsonl.gz','rt') as fp:
        for line in fp:
            alpha,co=json.loads(line);d=len(co)-1
            f=fmpz_poly([int(c)*Q**(d-j) for j,c in enumerate(co)])
            translated=f(lo)
            if any(v<0 for v in translated.coeffs()):
                if wp is not None:assert co==wp
                wp=co;winners.append(alpha)
            count+=1
    assert r['sigma_peak'][1] in winners
    return dict(n=n,where=where,masks=count,strict_lower_eigenvalue=[P,Q],maximizing_masks=winners,degree=len(wp)-1,
                exact_gram_top_polynomial=wp)
if __name__=='__main__':dump('spectral_winners.jsonl',[verify(n,w) for n in (12,64) for w in ('u','w','xH','y')])
