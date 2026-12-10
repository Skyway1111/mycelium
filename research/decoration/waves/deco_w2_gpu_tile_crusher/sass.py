import csv
import re
import subprocess
from collections import Counter
from pathlib import Path

obj='/usr/local/cuda/bin/cuobjdump'
specs={'winner':('solver','_Z5tiledILi512ELi15ELi60ELi32ELi6ELi256ELi32ELb0ELi1'),
       'generic':('solver','_Z5tiledILi512ELi15ELi55ELi32ELi6ELi256ELi32ELb0ELi1'),
       'wave1':('wave1','_Z5tiledILi256ELi16ELi13ELi2ELi2ELi256ELi32E'),
       'native':('native','_Z12searchKernel'),
       'sparse-cap7':('solver','_Z10sparseFullILi7ELi60ELi8ELi256ELb1ELb0EE'),
       'sparse7':('solver','_Z6sparseILi7ELi55ELi8ELi256ELb1ELb0EE'),
       'sparse6':('solver','_Z6sparseILi6ELi55ELi32ELi128ELb1ELb0EE'),
       'diagonal':('solver','_Z8diagonalILi6ELi0ELi30ELi16'),
       'square-reg':('solver','_Z6squareILi5ELi0ELi30'),
       'square-sm64':('solver','_Z6squareILi5ELi1ELi30'),
       'square-sm32':('solver','_Z6squareILi5ELi2ELi30')}
for label,(binary,prefix) in specs.items():
    exe='build/'+binary
    symbols=subprocess.check_output([obj,'-symbols',exe],text=True)
    names=re.findall(r'^FUNC.*ENTRY\s+(\S+)',symbols,re.M)
    name=next(n for n in names if n.startswith(prefix))
    dump=subprocess.run([obj,'-sass','-fun',name,exe],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True)
    assert 'Function : '+name in dump.stdout
    Path(f'logs/{label}.sass').write_text(dump.stdout)
def hot(name):
    s=Path(f'logs/{name}.sass').read_text()
    code=[(int(m[1],16),m[2].strip()) for m in re.finditer(r'/\*([a-f0-9]{4,})\*/\s+([^;\n]+);',s)]
    end,body=next((addr,txt) for addr,txt in reversed(code) if 'BRA.U !UP0' in txt)
    start=int(re.search(r'0x([0-9a-f]+)',body)[1],16)
    tests=[(a,t) for a,t in code if a>=start and a<end and '@!' in t and 'BRA ' in t]
    skip,br=tests[0]; join=int(re.search(r'0x([0-9a-f]+)',br)[1],16)
    common=[t for a,t in code if start<=a<=skip or join<=a<=end]
    ops=Counter(t.split()[0].split('.')[0] for t in common)
    return [name,hex(start),hex(skip),hex(join),hex(end),32,len(common),len(common)/32,ops['SHF'],ops['LOP3'],ops['IMAD'],ops['LDS']]
with open('logs/sass-counts.csv','w') as f:
    w=csv.writer(f);w.writerow('kernel start cold_branch join loop_end candidates instructions instructions_per_candidate SHF LOP3 IMAD LDS'.split())
    for name in ('winner','generic'):w.writerow(hot(name))
