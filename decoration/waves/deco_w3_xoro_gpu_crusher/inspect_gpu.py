"""Count static SASS instructions per kernel in the two native binaries."""
import csv
from collections import Counter
from pathlib import Path
import re
import subprocess
from bench import HERE,LOG

rows=[]
for binary in ['reference','xoro2_gpu']:
    sass=subprocess.check_output(['/usr/local/cuda/bin/cuobjdump','--dump-sass',str(HERE/binary)],text=True)
    for mangled,body in re.findall(r'Function : (\S+)(.*?)(?=\n\s*Function :|\Z)',sass,re.S):
        name=subprocess.check_output(['c++filt',mangled],text=True).strip().split('(')[0]
        ops=Counter(re.findall(r'/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9]*)[.\s;]',body))
        rows.append((binary,name,sum(ops.values()),ops['LOP3']))
with (LOG/'sass.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['binary','kernel','static_instructions','lop3','lop3_fraction'])
    for binary,name,total,lop in rows:writer.writerow([binary,name,total,lop,f'{lop/total:.6f}'])
