import json,random
from verify_prefix import parameters,inverse
from common import G,K1,K2
n=64;f=5;l=n-f;a=30;b=27;mask=(1<<64)-1;low=(1<<32)-1
diff,key,groups=parameters(n,f)
rng=random.Random(127771)
def F(u):
    y=(u^(u>>a))*K1&mask
    return (y^(y>>b))*K2&mask
for _ in range(8192):
    base=rng.getrandbits(l);other=base
    for j in range(20):
        test=other^1<<rng.randrange(l)
        if key(base)==key(test):other=test
    assert groups(base)==groups(other)
    for g in groups(base):
        prefixes={(F(base^diff[z])&low,F(((base^diff[z])+G)&mask)&low) for z in g}
        assert len(prefixes)==1
print(json.dumps(dict(base_pairs=8192,high_words_per_base=32,bit_flip_trials=8192*20)))
