"""Exact mean of the three-window support intersected with the conditional physical displacement."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fractions import Fraction
import argparse
import json
import subprocess
from structural import HERE

W4 = HERE.parent/'xsetseed_astra_w4_setjoin'
BUILD = HERE/'tmp'


def build():
    src = (W4/'ideal_mean.cpp').read_text().replace('#include "audit_core.hpp"',
        '#include "audit_core.hpp"\n#include "displacement.hpp"\n#include <map>\n#include <set>')
    old = '    std::vector<Event> events;'
    assert src.count(old) == 1
    additions = r'''
    const Displacements physical("displacement.bin");
    struct Endpoint { int pos, weight; };
    std::vector<std::set<int>> small_raw(F);
    if(small){
        for(U u=0;u<=a.f.m;u++){
            U v=(u+G)&a.f.m,x=u^(u>>a.f.a),y=v^(v>>a.f.a);
            int delta=(int(y)-int(v))-(int(x)-int(u));
            small_raw[x&(F-1)].insert(delta);
        }
    }
    std::vector<std::vector<Endpoint>> boundaries((2*F-1)*step);
    for(int t=1-F;t<F;t++)for(unsigned low=0;low<step;low++){
        if(((I1*U(t)-G-low)&(F-1))!=0)continue;
        std::map<int,int> change;
        for(int l=std::max(0,-t);l<std::min(F,F-t);l++){
            if(small){
                for(int d:small_raw[I1*l&(F-1)])if((U(d)&(step-1))==low){
                    int q=(d-int(low))/step;
                    ++change[q];--change[q+1];
                }
                continue;
            }
            unsigned tag=physical.key(F,I1*l,low);
            for(unsigned j=physical.starts[tag];j<physical.starts[tag+1];j++){
                auto range=physical.ranges[j];
                ++change[range.lo]; --change[range.hi+1];
            }
        }
        auto& row=boundaries[(t+F-1)*step+low];
        for(auto [pos,weight]:change)if(weight)row.push_back({pos,weight});
    }
'''
    src=src.replace(old,additions+old)
    start=src.index('            long long first=')
    end=src.index('\n        }\n    }\n    std::sort(events', start)
    # The sweep integrates the signed boundary measure. For each quotient knot q,
    # active[q mod B] gains its new high-translation tent. A separate seam event
    # establishes the mass already active at x=0.
    src=src[:start]+r'''
            const auto& row=boundaries[(t+F-1)*step+low];
            if(row.empty())continue;
            int baselow=(raw>>stepbits)&(B-1),basehigh=(raw>>(stepbits+b))&(B-1);
            for(auto [pos,weight]:row){
                int v=(pos-baselow)>>b;
                unsigned x=(pos-baselow)&(B-1);
                unsigned cy=K1*U(v-basehigh)&(B-1);
                long long c=static_cast<long long>(accepted)*weight;
                events.push_back({x,cy,c});
            }
            // At x=0, each signed breakpoint has already changed the accumulated
            // coefficient for every v with baselow+vB >= pos. All endpoints fit
            // a span shorter than B, so only the period in between can be nonzero.
            int v0=(row.front().pos-baselow)>>b, v1=(row.back().pos-baselow)>>b;
            long long partial=0;size_t j=0;
            for(int v=v0;v<=v1+1;v++){
                while(j<row.size()&&row[j].pos<baselow+(long long)v*B)partial+=row[j++].weight;
                if(partial){
                    unsigned cy=K1*U(v-basehigh)&(B-1);
                    events.push_back({0,cy,static_cast<long long>(accepted)*partial});
                }
            }
            if(small)for(int mid=1-H;mid<H;mid++)for(int high=1-H;high<H;high++){
                U d=(raw+I1*(U(mid)+(U(high)<<b))*step)&a.f.m;
                int delta=(int(d)^(1<<(n-1)))-(1<<(n-1));
                int hits=0;
                for(int l=std::max(0,-t);l<std::min(F,F-t);l++)hits+=small_raw[I1*l&(F-1)].contains(delta);
                literal+=S(accepted)*hits*(H-std::abs(mid))*(H-std::abs(high));
            }
            ++queries;'''+src[end:]
    code=BUILD/'delta_mean.cpp';code.write_text(src)
    exe=BUILD/'delta_mean'
    subprocess.run(['g++','-std=c++20','-O3','-march=native','-I'+str(HERE),
                    '-I'+str(W4),str(code),'-o',str(exe)],check=True)
    return exe


def main():
    p=argparse.ArgumentParser();p.add_argument('cuts',nargs='*',type=int);p.add_argument('--check',action='store_true');p.add_argument('--workers',type=int,default=2)
    p.add_argument('--batches',type=int);p.add_argument('--batch-size',type=int,default=1)
    a=p.parse_args();exe=build()
    if a.check:
        for n,k in ((12,1),(16,2),(20,2)):
            row=subprocess.check_output([exe,str(n),str(k),W4/'directions.txt'],cwd=HERE,text=True)
            print(row.strip())
        return
    if not a.cuts:p.error("supply a cut or --check")
    def one(job):
        k,i=job
        stop=min(i+a.batch_size,1<<k)
        f=BUILD/f'delta-{k}-{i}-{stop}.json'
        if not f.exists():
            result=subprocess.check_output([exe,'64',str(k),W4/'directions.txt',str(i),str(stop)],text=True,cwd=HERE)
            f.write_text(result)
        out=json.loads(f.read_text());assert (out['first_top'],out['past_top'],out['n'],out['k'],out['disjoint'])==(i,stop,64,k,True)
        return out
    jobs=[]
    for k in a.cuts:
        ids=list(range(0,1<<k,a.batch_size))
        if a.batches:ids=ids[:a.batches]
        jobs.extend((k,i) for i in ids)
    with ThreadPoolExecutor(a.workers) as w:
        results=list(w.map(one,jobs))
    for k in a.cuts:
        rows=[r for r in results if r['k']==k]
        total=sum(int(v['ideal_numerator']) for v in rows);den=1<<rows[0]['leaf_denominator_power']
        if rows[-1]['past_top']==1<<k:
            out=dict(k=k,numerator=total,denominator=den,batches=len(rows),event_count=sum(v['events'] for v in rows))
            (HERE/f'delta-mean-{k}.json').write_text(json.dumps(out)+'\n')
        print(k,len(rows),total,den,flush=True)


if __name__=='__main__':main()
