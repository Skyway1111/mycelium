"""Compare every bitset index to an opposite-branch scan and check exact full-tile traffic."""
import csv,subprocess
from structural import HERE
from shared_work import rows
fields='k bins family shared oracle_points unary_builds word_lookups bucket_updates verifications seeds logical_table_read_bytes logical_table_write_bytes scalar_predicates scalar_raw_mask_bytes search_ns oracle_ns'.split()
plans={(v['k'],v['bins'],v['shared']):v for v in rows()}
for op,dest in [('audit','word-slices.csv'),('overlaps','overlap-slices.csv')]:
    with (HERE/dest).open('w') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow(fields)
        for k,bins in sorted({key[:2] for key in plans}):
            if op=='overlaps' and (k,bins)!=(7,32):continue
            res=subprocess.check_output([str(HERE/'word'),op,str(k),str(bins)],text=True)
            cases=list(csv.reader(res.splitlines()));assert len(cases)==(4 if op=='audit' else k+1)
            for case in cases:
                r=dict(zip(fields,map(int,case),strict=True));p=plans[k,bins,r['shared']]
                if k<=8:
                    for name in ('unary_builds','word_lookups','bucket_updates','logical_table_read_bytes','logical_table_write_bytes','scalar_predicates','scalar_raw_mask_bytes'):
                        assert r[name]*(1<<64)==p[name]*r['oracle_points'],(k,bins,r['shared'],name)
                out.writerow(case)
            f.flush()
