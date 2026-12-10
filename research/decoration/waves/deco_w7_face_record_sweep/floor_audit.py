from pathlib import Path
import random
import subprocess
cache=Path('../deco_w2_crazy_mc_hunter/.build').resolve()
jdk=cache/'jdk/bin'
cp=':'.join([str(Path('.build/classes').resolve()),str(cache/'1.21/named.jar'),*map(str,(cache/'1.21/META-INF/libraries').rglob('*.jar'))])
Path('.build/classes').mkdir(exist_ok=True)
subprocess.run([jdk/'javac','-proc:none','-cp',cp,'-d','.build/classes','../deco_w6_super_template_hunt/Bedrock.java'],check=True)
rng=random.Random(7641999375205503142)
samples=[(rng.randrange(-2**63,2**63),rng.randrange(-1874998,1874999),rng.randrange(-1874998,1874999)) for i in range(2048)]
args=''.join(f'0 {w} {cx} {cz}\n' for w,cx,cz in samples)
with open('logs/floor-audit.tsv','w') as out:
    print('y','positions','bedrock','mismatches',sep='\t',file=out)
    for y in range(-64,-58):
        p=Path('.build/floor.point');p.write_text(f'3 {y} 11\n')
        java=subprocess.check_output([jdk/'java','-XX:-UsePerfData','-Djava.io.tmpdir=.build','-Dlog4j2.configurationFile=../deco_w2_crazy_mc_hunter/log4j.xml','-cp',cp,'Bedrock',p],input=args,text=True)
        clear={int(line.split()[1]) for line in java.splitlines()}
        positions=''.join(f'{w} {16*cx+3} {y} {16*cz+11}\n' for w,cx,cz in samples)
        native=subprocess.check_output(['.build/score','--floor'],input=positions,text=True).splitlines()
        assert all((a=='0')==(w in clear) for (w,_,_),a in zip(samples,native,strict=True))
        print(y,len(samples),len(samples)-len(clear),0,sep='\t',file=out)
