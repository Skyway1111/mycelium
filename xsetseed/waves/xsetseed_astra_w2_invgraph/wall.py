import json,subprocess,time
data=json.loads(subprocess.check_output(['./make_input']))
for rep,bits in enumerate([20,32,42,42,42]):
    start=data['index']>>bits<<bits
    begin=time.monotonic_ns()
    output=subprocess.check_output(['./gpu','--scan','input_dense.txt',hex(start),str(bits)],timeout=15,text=True)
    sec=(time.monotonic_ns()-begin)*1e-9
    hits=[int(x,16)for x in output.split()]
    assert data['u'] in hits
    print(json.dumps(dict(bits=bits,start=start,seconds=sec,Bps=2**bits/sec/1e9,hits=hits)),flush=True)
