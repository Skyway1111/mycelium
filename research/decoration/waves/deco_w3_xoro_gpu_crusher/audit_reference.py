"""Compute the canonical transcripts directly from a known native state."""
import re
import sys
from pathlib import Path
from bench import HERE,targets
sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent/'deco_w2_xoro_sub38_crusher'))
from circuit import setup
from model import trace
from cuda_graph import GUESS

def transcripts(lo,hi):
    rec=trace(lo,hi,2)
    raw=sum(x<<(64*i) for i,x in enumerate([lo,hi,rec[0]['ca'],rec[0]['cb'],rec[1]['ca'],rec[1]['cb']]))
    _,_,forms,_,_=setup(False)
    order=map(int,(HERE.parent/'deco_w2_xoro_sub38_crusher'/'full.order').read_text().split())
    p=sum(((raw & forms[k]).bit_count() & 1)<<i for i,k in enumerate(order))
    ref=0
    for i,name in enumerate(GUESS):
        step,word,b=re.fullmatch(r'S([12])_(\w+)\[(\d+)\]',name).groups()
        ref|=((rec[int(step)-1][word]>>int(b))&1)<<i
    return ref,p

if __name__=='__main__':
    for lo,hi in [targets()[0][0],(0xf2bb1e7ff692b4cf,0x3b7a5493e096aa75)]:
        r,p=transcripts(lo,hi)
        print(f'{lo:x} {hi:x} ref {r:x} wave2 {p:x} prefix19 {p&((1<<19)-1)}')
