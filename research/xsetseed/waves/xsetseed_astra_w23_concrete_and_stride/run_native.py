import csv
import subprocess
import sys
from structural import HERE

fields='k family shared oracle_points postings bin_probes bin_entries coherent3 wrapped stride offset_reads center_reads resident_centers borrow_steps ideal_pairs verifications seeds static_payload_bytes search_ns axis_calls logical_index_read_bytes logical_index_write_bytes'.split()
delta = '--delta' in sys.argv
if delta: fields += ['displacement_before_borrow','full_equality_tests','displacement_table_read_bytes']
with (HERE/('delta-slices.csv' if delta else 'slices.csv')).open('w') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(fields)
    for k in range(6,15):
        run=subprocess.run([str(HERE/'native'),'audit-delta' if delta else 'audit',str(k)],capture_output=True,text=True,check=True)
        data=list(csv.reader(run.stdout.splitlines()))
        assert len(data)==4 and all(len(row)==len(fields) for row in data)
        w.writerows(data);f.flush()
