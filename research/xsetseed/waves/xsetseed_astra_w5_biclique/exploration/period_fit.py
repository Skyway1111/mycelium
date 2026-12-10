import numpy as np
from itertools import product
from scipy.optimize import differential_evolution
from fit_kernel import memory
from sys import argv
def necklaces(n):
    out=[]
    for m in range(1,n+1):
        for w in product(range(2),repeat=m):
            if not sum(w) or any(w[j:]+w[:j]<=w for j in range(1,m)):continue
            out.append(w)
    return out
def scores(par,words):
    P=memory(par); S=P.copy();S[0,:]*=-1
    M=np.tile(np.eye(len(P)),(len(words),1,1))
    for i in range(max(map(len,words))):
        pi=[j for j,w in enumerate(words) if len(w)>i and not w[i]]
        si=[j for j,w in enumerate(words) if len(w)>i and w[i]]
        M[pi]=M[pi]@P
        M[si]=M[si]@S
    return np.max(abs(np.linalg.eigvals(M)),axis=1)**(1/np.array([sum(w) for w in words]))
if __name__=='__main__':
    w=necklaces(9)
    for m in map(int,argv[1:]):
        active=necklaces(4)
        for i in range(4):
            sol=differential_evolution(lambda p:max(scores(p,active)),[(.12,.65)]*m,popsize=5,maxiter=40,tol=1e-5,seed=123+i)
            s=scores(sol.x,w)
            print(m,sol.x,sol.fun,max(s),w[np.argmax(s)],flush=True)
            if max(s)<.593:break
            for k in np.argsort(s)[-4:]:
                if w[k] not in active:active.append(w[k])
