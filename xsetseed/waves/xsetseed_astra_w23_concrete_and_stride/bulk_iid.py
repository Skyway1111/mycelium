"""Certified disjoint renewal after replacing the old per-word prices by typed prices."""
import argparse,csv,json,subprocess
from fractions import Fraction as Q
from structural import HERE
from bulk_price import W22,orbit,prior_catalogue

def main():
    p=argparse.ArgumentParser();p.add_argument('--max-width',type=int,default=12);p.add_argument('--slab',type=int,default=2048);p.add_argument('--states',type=int,default=150000);p.add_argument('--tag',default='bulk');o=p.parse_args()
    old=prior_catalogue().splitlines();cat={}
    for x in old:
        L,s,t,g,c=map(int,x.split());cat[L,s,t]=(g,c)
    changed=0;representatives=0
    for L in range(7,o.max_width+1):
        rows=list(csv.DictReader((HERE/f'priced-{L}.csv').open()))
        for v in rows:
            a,b=int(v['s']),int(v['t']);g=int(v['new_gain']);c=int(v['cut_ceiling'])
            if g<=int(v['old_gain']):continue
            assert (HERE/'potentials'/f'{L}-{a}-{b}.npz').exists();representatives+=1
            for s,t in orbit(L,a,b):
                key=L,s,t
                if cat.get(key,(0,0))[0]<g:cat[key]=(g,c);changed+=1
    inp=''.join(f'{L} {s} {t} {g} {c}\n' for (L,s,t),(g,c) in cat.items())
    (HERE/'tmp'/f'{o.tag}-patterns.txt').write_text(inp)
    exe=HERE/'tmp'/'renewal';subprocess.run(['g++','-O3','-std=c++20',str(W22/'renewal.cpp'),'-o',str(exe)],check=True)
    result=subprocess.check_output([str(exe),str(o.slab),str(o.states),'5'],input=inp,text=True)
    (HERE/f'{o.tag}-renewal.csv').write_text(result);_,_,_,h,scale,reward,_,_,charge=map(int,result.splitlines()[-1].split(','))
    gain=Q(reward,h*scale*10**6);cost=Q(charge,h*scale*10**6)
    # Leave a strictly positive LLN margin below the 2.5T visible prefix.
    v=Q(5,2)/(1+cost);span=Q((v*10**5).__floor__()-1,10**5);assert span*(1+cost)<Q(5,2)
    out=dict(width=o.max_width,representatives=representatives,changed_words=changed,words=len(cat),slab=h,span=str(span),price_per_T=str(span*gain),charge_per_T=str(span*cost),decimal=float(span*gain),charge=float(span*cost))
    (HERE/f'{o.tag}-iid.json').write_text(json.dumps(out)+'\n');print(out)
if __name__=='__main__':main()
