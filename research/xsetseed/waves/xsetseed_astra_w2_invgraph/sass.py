import json,re,collections
text=open('gpu.sass').read()
parts=re.split(r'Function : (\S+)',text)
build=open('build.log').read()
for name,body in zip(parts[1::2],parts[2::2]):
    sel=next((s for s in ['warpjoinILi5ELi5ELb0','grayILi4','flatILi16ELb0','rectangleILi4'] if s in name),None)
    if not sel:continue
    counter=collections.Counter()
    asm=[]
    for m in re.finditer(r'/\*([0-9a-f]+)\*/\s+(?:@[!A-Z0-9]+\s+)?([A-Z][.A-Z0-9_]+)\s+([^;]*);',body):
        pc,op,args=m.groups();counter[op.split('.')[0]]+=1;asm.append((pc,op,args.strip()))
    r=re.search(re.escape('Function properties for '+name)+r'.*?Used (\d+) registers',build,re.S)
    print(json.dumps(dict(kernel=name,instructions=sum(counter.values()),registers=int(r[1]),opcodes=counter)))
    if sel.startswith('warpjoin'):
        with open('warp55.sass','w') as f:f.writelines(f'{pc} {op} {args}\n' for pc,op,args in asm)
