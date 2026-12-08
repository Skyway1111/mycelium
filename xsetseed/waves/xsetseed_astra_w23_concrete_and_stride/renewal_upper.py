"""Disjoint-price upper bound by charging for a possible crossing interval on every state reset."""
import argparse,json,subprocess
from fractions import Fraction as Q
from structural import HERE
W22=HERE.parent/'xsetseed_astra_w22_periodic_scores'
def build():
    src=(W22/'renewal.cpp').read_text();old='price=price/tick*tick;';assert src.count(old)==1;src=src.replace(old,'price=(price+tick-1)/tick*tick;')
    a=src.index('     // Retain any affordable');b=src.index('   }next[c]',a)
    src=src[:a]+'''     int crossing=0; for(auto [v,gap]:to)crossing+=future(v,gap);
     delta+=crossing;target=0;
'''+src[b:]
    mark=' for(size_t id=0;id<states.size();++id)';assert src.count(mark)==1
    src='#include <functional>\n'+src.replace(mark,''' std::map<std::pair<int,int>,int> memo;
 std::function<int(int,int)> future=[&](int u,int gap){
   if(!u||dag[u].future<=gap)return 0;
   auto key=std::make_pair(u,gap);auto it=memo.find(key);if(it!=memo.end())return it->second;
   long long sum=0;for(auto v:dag[u].to)if(v)sum+=std::max(0,dag[v].price-gap)+future(v,gap);
   return memo[key]=int((sum+3)/4);
 };
'''+mark)
    old='W[i]=v/4;';assert src.count(old)==1;src=src.replace(old,'W[i]=(v+3)/4;')
    code=HERE/'tmp'/'upper.cpp';code.write_text(src);exe=HERE/'tmp'/'upper'
    subprocess.run(['g++','-O3','-std=c++20',str(code),'-o',str(exe)],check=True);return exe

def main():
    p=argparse.ArgumentParser();p.add_argument('--states',type=int,default=200000);p.add_argument('--tick',type=int,default=100);p.add_argument('--slab',type=int,default=512);a=p.parse_args();exe=build()
    inp=(HERE/'tmp'/'bulk-patterns.txt').read_text();result=subprocess.check_output([str(exe),str(a.slab),str(a.states),str(a.tick)],input=inp,text=True)
    _,_,states,h,scale,root,lo,hi,charge=map(int,result.splitlines()[-1].split(','));bound=Q(5*hi,2*scale*10**6)
    out=dict(states=states,tick_microbits=a.tick,horizon=h,scale=scale,max_upper_increment=hi,upper=str(bound),decimal=float(bound))
    file=HERE/f'upper-{a.tick}.json';file.write_text(json.dumps(out)+'\n');print(out)
if __name__=='__main__':main()
