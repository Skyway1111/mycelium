"""Cut ranks on dense observation matrices, and all compatible syndrome triples."""
import csv
import random
import sys
from certificates import rank
from fiber import matrix

out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('n sampled_orders min_mid_log_states max_mid_log_states min_centroid_log_triples max_centroid_log_triples'.split())
for n in [*range(12,25),64]:
    rng=random.Random(12987+n)
    cols=matrix(n,rng)+matrix(n,rng)
    mid=[]
    tree=[]
    for _ in range(256):
        rng.shuffle(cols)
        mid.append(rank(cols[:n])+rank(cols[n:])-n)
        a=2*n//3
        b=4*n//3
        tree.append(rank(cols[:a])+rank(cols[a:b])+rank(cols[b:])-n)
    out.writerow((n,len(mid),min(mid),max(mid),min(tree),max(tree)))
