"""Freeze and recheck the native 7-bit score proposal in Wave 22's integer convention."""
from structural import HERE
import json,sys
import numpy as np
sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w22_periodic_scores'))
from proofs import freeze,certificate,PRICE
def main():
    dest=HERE/'score7.npz'
    if '--freeze' in sys.argv:
        u,v=freeze(HERE/'candidate-7-0-0.npz')
        np.savez_compressed(dest,U=u,V=v)
    with np.load(dest) as f:
        gain,cut,edges,_=certificate(7,0,0,f['U'],f['V'])
        row=dict(L=7,s=0,t=0,labels=f['U'].shape[1],edges=edges,gain=str(gain),cut=str(cut),
                 gain_microbits_floor=int(PRICE*gain),cut_microbits_ceil=(PRICE*cut).__ceil__())
    print(json.dumps(row))
if __name__=='__main__':main()
