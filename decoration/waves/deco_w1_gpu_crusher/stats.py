import csv, math, statistics as st
from collections import defaultdict
from verify import fixed

def rows(name): return list(csv.DictReader(open('logs/'+name+'.csv')))
def summary():
    by=defaultdict(lambda:defaultdict(list))
    for r in rows('coordinate-final'):
        key=(int(r['x']),int(r['z']))
        if key!=(5,7): by[key][r['method']].append(float(r['checked_Gs']))
    for r in rows('paired'):
        by[5,7][r['method']].append(float(r['checked_Gs']))
    result=[]
    for (x,z),data in by.items():
        native=st.median(data['ref120'])*32
        for m,rates in data.items():
            f=fixed(x,z) if m=='auto' else 5
            g=st.median(rates); effective=g*(1<<f)
            factor=effective/native
            result.append([x,z,m,f,len(rates),g,effective,2**64/(effective*1e9*86400),factor,math.log2(factor),59-math.log2(factor)])
    with open('logs/summary.csv','w') as out:
        w=csv.writer(out); w.writerow('x z method fixed_bits reps checked_Gs effective_world_Gs full_days speed_over_native bits_saved local_score'.split());w.writerows(result)
    return result
if __name__=='__main__':
    for row in summary(): print(*[round(v,6) if isinstance(v,float) else v for v in row])
