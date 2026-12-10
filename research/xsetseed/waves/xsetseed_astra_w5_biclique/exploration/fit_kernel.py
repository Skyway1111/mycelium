import numpy as np
from scipy.optimize import differential_evolution, minimize
from itertools import product
from sys import argv
def memory(par):
    m=len(par)+1
    P=np.zeros((m,m))
    P[range(m),[min(k+1,m-1) for k in range(m)]]=1-np.r_[0,par]
    P[:,0]=np.r_[0,par]
    return P

def score(par,depth=12):
    P=memory(par);pi=np.linalg.solve((np.eye(len(P))-P.T+1),np.ones(len(P)))
    v=np.ones((1,len(P))); sig=np.ones(len(P));sig[0]=-1
    worst=0
    for i in range(depth):
        p=v@P.T
        s=p*sig/.6
        worst=max(worst,np.max(abs(s@pi)))
        v=np.vstack([p,s]) if i else s
    return worst
if __name__=='__main__':
    for m in map(int,argv[1:]):
        sol=differential_evolution(lambda p:score(p),[(.12,.65)]*m,seed=44,popsize=6,tol=1e-5,maxiter=75)
        print(m,sol.x,sol.fun,score(sol.x,17),flush=True)
