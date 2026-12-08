#!/usr/bin/env python3
"""Render exact input/output bit dependencies using the reproduced witnesses."""
import json
from pathlib import Path

def block(name,arr):
    rows=[f'<section><h3>{name}</h3><div class="scale"><i></i><span><b>0</b><b>16</b><b>32</b><b>48</b><b>63</b></span></div>']
    for j in range(9):
        a=int(arr[j],16)
        if j==8:assert all(int(k,16)==a for k in arr[8:])
        paths=''.join(f'M{i} 0h.92v1H{i}z' for i in range(64) if a>>i&1)
        label=str(j) if j<8 else '8–63'
        rows.append(f'<div class="r"><em>{label}</em><svg viewBox="0 0 64 1" preserveAspectRatio="none" aria-label="{a.bit_count()} of 64 input bits"><path d="{paths}"/></svg></div>')
    rows.append('</section>');return ''.join(rows)

if __name__=='__main__':
    p=Path(__file__).parent
    r=json.loads((p/'full.json').read_text())['support_witness_masks']
    head="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>
    *{box-sizing:border-box}body{font-family:var(--font-sans,system-ui);margin:0;color:var(--foreground,#263849)}
    main{width:100%}h2,h3,p{margin:0}h2{font-size:1.18rem}p{margin:5px 0 10px;font-size:.88rem;line-height:1.4}
    section{margin:12px 0 0}h3{font-size:.89rem}.scale,.r{display:grid;grid-template-columns:35px 1fr;align-items:center}
    .scale span{display:flex;justify-content:space-between;padding:3px 0}.scale b,em{font:normal 10px var(--font-mono,monospace)}
    em{text-align:right;padding-right:6px}.r{height:12px}svg{width:100%;height:8px;background:var(--secondary,#eee);color:var(--chart-2,#397378)}
    path{fill:currentColor}section:nth-of-type(2) svg{color:var(--chart-1,#3b649b)}section:nth-of-type(3) svg{color:var(--chart-3,#9b673e)}
    </style><main><h2>Which input bits can change each output bit?</h2>
    <p>Columns are input bits. Rows are output bits. A filled cell has a witnessed bit flip. Bits 8 through 63 share the same pattern in each panel.</p>"""
    panels=[('Forward mixer · seed input',r['mix']),('Inverse mixer · folded output input',r['inv']),('XOR of the two mixer outputs · seed input',r['pair_xor'])]
    (p/'dependencies.html').write_text(head+''.join(block(k,v) for k,v in panels)+'</main></html>')

