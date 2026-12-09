import csv
from pathlib import Path
import struct
import subprocess

exe='.build/pure_super_miner'
controls=[(-6891848762888992262,62,44),(1403213307165593138,60,22)]
with Path('results/reference_filter.tsv').open('w') as out:
    print('decoration','filter','gate','buried','medium','small','overlay','passes','tileEmitted','model26','model6',sep='\t',file=out)
    for d,size,face in controls:
        seed=struct.pack('<q',d)
        model=next(csv.DictReader(subprocess.check_output(['.build/score','pure'],input=seed).decode().splitlines(),delimiter='\t'))
        assert (int(model['size26']),int(model['best6']))==(size,face)
        for mode in ('focused','broad'):
            stats=subprocess.check_output([exe,'audit',str(d),mode],text=True).split()
            start=(((d+60020)^0x6a09e667f3bcc909)&((1<<64)-1))&~4095
            raw=subprocess.check_output([exe,str(start),'4096',mode])
            assert (d,) in struct.iter_unpack('<q',raw) and stats[-1]=='1'
            print(d,mode,*stats[1:],1,size,face,sep='\t',file=out)
with Path('results/rarity_audit.log').open('w') as out:
    for mode in ('pure','fossil'):
        subprocess.run([f'.build/{mode}_super_miner','audit-tiles','131072'],stdout=out,check=True)
