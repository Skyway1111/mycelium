"""Exact joint stride/ideal-completion mean. Reuse Wave 4's integer transfer and sweep."""
import argparse,json,subprocess
from structural import HERE,native_window,brute_edges,I
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=HERE.parent/'xsetseed_astra_w4_setjoin'
B=HERE/'tmp'
def build():
    B.mkdir(exist_ok=True)
    src=(D/'ideal_mean.cpp').read_text()
    needle='long long coeff=accepted*(F-std::abs(t));++queries;'
    assert src.count(needle)==1
    src=src.replace(needle,'long long coeff=accepted*stride[t+F-1]; if(!coeff)continue; ++queries;')
    needle='std::vector<Event> events;'
    assert src.count(needle)==1
    src=src.replace(needle,'''std::vector<int> stride(2*F-1);
    std::vector<bool> allowed(F*F);
    for(int x=0;x<F;x++)for(int y=0;y<F;y++)for(int carry=0;carry<2;carry++)
        allowed[(x^y)*F+(((x+G)^(y+(G>>30)+carry))&(F-1))]=true;
    for(int l=0;l<F;l++)for(int h=0;h<F;h++)
        stride[F-1+h-l]+=allowed[(I1*l&(F-1))*F+(I1*h&(F-1))];
    std::vector<Event> events;''')
    (B/'ideal.cpp').write_text(src)
    subprocess.run(['g++','-std=c++20','-O3','-march=native','-I'+str(D),str(B/'ideal.cpp'),'-o',str(B/'ideal')],check=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('k',type=int);p.add_argument('--workers',type=int,default=2);p.add_argument('--parts',type=int,default=0);a=p.parse_args()
    build();k=a.k
    batch=1<<(8-k) if k<=8 else 1
    def one(j):
        f=B/f'ideal-{k}-{j}.json'
        if not f.exists():
            res=subprocess.run([str(B/'ideal'),'64',str(k),str(D/'directions.txt'),str(j),str(j+batch)],capture_output=True,text=True,check=True)
            row=json.loads(res.stdout)
            assert row['n']==64 and row['k']==k and row['disjoint']
            f.write_text(res.stdout)
        return json.loads(f.read_text())
    js=list(range(0,1<<k,batch))
    if a.parts:js=js[:a.parts]
    with ThreadPoolExecutor(a.workers) as pool:results=list(pool.map(one,js))
    if len(results)*batch==1<<k:
        assert [r['first_top'] for r in results]==js
        out={f:sum(int(v[f]) for v in results) for f in ['ideal_numerator','weighted_queries','events']}
        out.update(k=k,denominator=1<<results[0]['leaf_denominator_power'],batches=len(results))
        (HERE/f'ideal-stride-{k}.json').write_text(json.dumps(out)+'\n')
    print(k,len(results),sum(int(v['ideal_numerator']) for v in results),flush=True)
if __name__=='__main__':main()
