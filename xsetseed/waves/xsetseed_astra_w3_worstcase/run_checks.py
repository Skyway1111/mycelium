import subprocess, json
def check(n,h,bits,kind,start):
    raw=subprocess.check_output(['./verify',str(n),str(h),str(bits),str(kind),str(start)],text=True)
    return json.loads(raw)
if __name__=='__main__':
    with open('solver_checks.jsonl','w') as f:
        for n in range(12,25):
            h=2 if n<18 else 3
            for kind in ([0,1,2] if n in (12,16,20,24) else [n%3]):
                print(json.dumps(check(n,h,n-h,kind,0)),file=f,flush=True)
        for k in range(3):
            for start in [0,0x123456789abc000, (1<<59)-(1<<16)]:
                print(json.dumps(check(64,5,16,k,start)),file=f,flush=True)
