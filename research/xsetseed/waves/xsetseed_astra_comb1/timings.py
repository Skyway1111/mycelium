import subprocess,csv
from pathlib import Path
def parse(line):
    a=line.split(' seeds')[0].split()
    return dict(zip(a[1::2],a[2::2]))
with open('timing_trials.csv','w') as out:
    w=csv.DictWriter(out,fieldnames=['n','trial','brute','setup','dfs']);w.writeheader()
    for n in (12,16,20,24,28):
        for trial in range(3):
            if not trial:
                line=Path(f'dfs{n}.csv').read_text().splitlines()[0]
            else:line=subprocess.check_output(['./bench',str(n),f'matrix{n}'],text=True).splitlines()[0]
            r=parse(line)
            w.writerow(dict(n=n,trial=trial,**{k:r[k] for k in ('brute','setup','dfs')}));out.flush()

