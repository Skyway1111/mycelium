"""Count issued instructions along the reject path, explicitly replaying inner loops."""
from collections import Counter
from pathlib import Path
from csv import writer
import re

def function(path,name=''):
    s=Path(path).read_text().split('Function : '+name,1)[1].split('Function :')[0]
    return {int(a,16):t.strip() for a,t in re.findall(r'/\*([0-9a-f]{4,})\*/\s+([^;\n]+);',s)}

def cut(code,low,high):return [code[a] for a in range(low,high+1,16)]
def target(s):return int(re.search(r'0x([0-9a-f]+)\s*$',s)[1],16)
def op(t):return t.split()[int(t.startswith('@'))].split('.')[0]
rows=[]
def record(name,segments):
    seq=sum(segments,[]);c=Counter(map(op,seq));names='SHF LOP3 IMAD IADD IADD3 LEA LDS LD LDG'.split()
    rows.append([name,len(seq),len(seq)/32,*[c[k] for k in names]])
old='../deco_w2_gpu_tile_crusher/logs/'
s=function(old+'winner.sass')
record('w2 numerical loop',[cut(s,0x1b90,0x8320),cut(s,0x8db0,0x8de0)])
s=function(old+'sparse-cap7.sass')
record('w2 sparse loop',[cut(s,0x1550,0x1590),cut(s,0x15a0,0x3250)*4,cut(s,0x3260,0x32a0),cut(s,0x3d60,0x3d80)])
for b in (5,6,7,8):
    s=function('logs/solver_v3.sass',f'_Z6lookupILi{b}E')
    skip=next(a for a,t in s.items() if ' BRA ' in t)
    st=target(s[skip]);end=next(a for a,t in s.items() if a>st and 'EXIT' in t)
    record(f'w3 b{b} after exception fork {st:#x}-{end:#x}',[cut(s,st,end)])
    record(f'w3 b{b} from entry on common path',[cut(s,0,skip),cut(s,st,end)])
s=function('logs/solver_v3.sass','_Z8allCarry')
back=next(a for a,t in s.items() if ' BRA ' in t)
st=target(s[back]);bar=next(a for a,t in s.items() if 'BAR.SYNC' in t)
end=next(a for a,t in s.items() if 'EXIT' in t)
record(f'w3 allCarry post-barrier {bar+16:#x}-{end:#x}',[cut(s,bar+16,end)])
# 512 descriptors, 256 threads. The setup loop has exactly two iterations.
record(f'w3 allCarry from entry, setup loop {st:#x}-{back:#x} twice',[cut(s,0,end),cut(s,st,back)])
with open('logs/sass.csv','w') as f:
    w=writer(f);w.writerow('path instructions per_candidate SHF LOP3 IMAD IADD IADD3 LEA LDS LD LDG'.split());w.writerows(rows)
print(Path('logs/sass.csv').read_text(),end='')

from hashlib import sha256
def digest(file,prefix):
    part=next(s for s in Path('logs/'+file+'.sass').read_text().split('Function : ') if s.startswith(prefix))
    words=re.findall(r'/\* (0x[0-9a-f]{16}) \*/',part)
    assert words
    return sha256(''.join(words).encode()).hexdigest()
with open('logs/smoke-code.txt','w') as out:
    for name in ['_Z8allCarry',*['_Z6lookupILi%dE'%b for b in (5,6,7,8)],'_ZN4axis4joinE']:
        actual=digest('join_gpu' if name.startswith('_ZN') else 'solver_v3',name)
        assert actual==digest('smoke',name)
        print(name,actual,file=out)
