from itertools import combinations
import numpy as np
from scipy.optimize import linprog
from sys import argv

for n in map(int,argv[1:]):
    masks=[x for x in range(1<<n) if not (x & (x>>1))]
    signs=np.array([[(-1)**((s&x).bit_count()) for x in masks] for s in range(1,1<<n)],dtype=float)
    bounds=np.array([.5**s.bit_count() for s in range(1,1<<n)])
    res=linprog(np.zeros(len(masks)),A_ub=np.vstack((signs,-signs)),b_ub=np.tile(bounds,2),A_eq=np.ones((1,len(masks))),b_eq=[1])
    print(n,res.message,flush=True)
