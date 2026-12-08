"""Read a supplied mixer, chart, target and binary row masks from JSON on stdin."""
import json
import sys
from verify import compile_chart

def integer(x):
    return int(x,0) if isinstance(x,str) else int(x)

def main():
    req=json.load(sys.stdin);n=integer(req['n']);N=1<<n
    I=pow(integer(req['K1']),-1,N);J=pow(integer(req['K2']),-1,N)
    p=req['chart'];options={k:integer(v) for k,v in p.items() if k not in ('kind','hull','taps','merge')}
    if 'taps' in p:options['taps']=tuple((integer(i),integer(c)) for i,c in p['taps'])
    if 'merge' in p:options['merge']=tuple(map(integer,p['merge']))
    c=compile_chart(n,p['kind'],I,J,integer(req['G'])%N,**options)
    rows=req['rows']
    if len(rows)!=n or any(len(pair)!=2 for pair in rows):raise ValueError("one pair of binary row masks per target bit")
    rowdata=''.join(f'{integer(l)} {integer(h)}\n' for l,h in rows)
    c.run(n,'input',integer(req['target']),p.get('hull',False),rowdata,stream=True)
if __name__=='__main__':main()
