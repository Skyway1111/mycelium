"""Count periodic origins from certified kernels and the physical graph relabelings."""
import csv
from bulk_price import HERE,W22
from graph import canonical,digit
from periodic_census import groups

def main():
    new={};old={}
    for r in csv.DictReader((HERE/'finite-duals.csv').open()):
        L=int(r['width']);s,t=r['s'],r['t'];key=canonical(L,digit(s,L),digit(t,L))[:2]
        filename=f'dual-{L}-{s}-{t}.npz'
        assert (HERE/filename).is_file() and (L,key) not in new
        new[L,key]=filename
    with (HERE/'periodic-origins.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['width','first','second','origins','kernel'])
        for L in (9,10,11,12):
            needed=groups(L)
            for r in csv.DictReader((W22/f'periodic-duals{L}.csv').open()):
                assert int(r['remaining_size_tests'])==0
                old[L,(int(r['s']),int(r['t']))]=f'../{W22.name}/periodic-duals{L}.csv'
            total=0
            for key,(a,b,events) in needed.items():
                witness=new.get((L,key),old.get((L,key),''))
                if witness:total+=len(events)
                w.writerow((L,a,b,len(events),witness))
            print(L,total)
if __name__=='__main__':main()
