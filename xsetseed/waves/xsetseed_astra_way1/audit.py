import json,math,pathlib
from common import K1,G,K,linear,instance,basis
from verify_trail import verify
def read(name):return [json.loads(line) for line in open(name+'.jsonl')]
ref={(r['n'],r['trial']):set(r['solutions']) for r in read('scan')}
assert len(ref)==18
for f in ['physical','lift']:
    for r in read(f):
        if r['n']<=32:
            assert set(r['solutions'])==ref[r['n'],r['trial']] and len(r['solutions'])==len(set(r['solutions']))
for f in ['sat_cadical','sat_cms','sat_z3','sat_long_cadical','sat_long_cms','sat_long_z3']:
    for r in read(f):
        exact=ref[r['n'],r['trial']]
        assert set(r['solutions'])<=exact
        if r['checks'][-1][0]=='unsat':assert set(r['solutions'])==exact
for r in read('cms_native'):
    assert set(v['solution'] for v in r['checks'] if v['status']=='sat')==ref[r['n'],r['trial']]
for r in read('allhulls'):
    for p,a in enumerate(r['depths']):assert sum(a['rank_hist'].values())==1<<p
assert all(l==u and status!='undetermined' for r in read('hulls') for l,u,status in r['profile'])
rows,d,t,seed,s=instance(64)
assert len(basis(r>>32 for r in rows[:32]))==32
stat=json.load(open('summary.json'))['union']
assert stat['certified_lower_bound']>2**58
for r in read('block_union12')+read('block_union16'):
    assert r['small_width_exact_union']*r['sum_ordered_intersections']>=r['sum_sizes']**2
c=json.load(open('trail_verified.json'))[-1]
assert verify(c)['certified_distinct_solutions']==2148163584
b=json.load(open('dense_certificate.json'))
assert verify(c,[int(x,16) for x in b['R_rows']],[int(x,16) for x in b['B_rows']])['certified_distinct_solutions']==1048908
w=json.load(open('offset_witness.json'));m=(1<<64)-1
def first(u):return K1*(u^(u>>30))&m
u=int(w['u'],16)
assert (first((u+G)&m)-first(u))&m==int(c['delta'],16)
print(json.dumps(dict(independently_scanned_cases=len(ref),exact_64_hull_profiles=sum(r['n']==64 for r in read('hulls')),
                        normalized_half_cut_rank=32,large_certificate=2148163584,dense_certificate=1048908,
                        shared_prefix_lower_bound=stat['certified_lower_bound'])))

