from experiment import *
for t in (0,1):
    rr,_=instance(64,t)
    inp='\n'.join(f'{r&((1<<64)-1)} {r>>64}' for r in rr)
    print(subprocess.check_output([ROOT/'hull',str(t),'512'],text=True,input=inp),end='')
