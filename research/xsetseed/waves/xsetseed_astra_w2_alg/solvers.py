import argparse, json, math, time
from common import *
def cp_or_mip(I,engine,cap):
    n=I['n']; m,a,b=params(n); mod=1<<n
    cp=engine.startswith('cp')
    hybrid=engine in ('cp-hybrid','cp-seed')
    if cp:
        from ortools.sat.python import cp_model
        M=cp_model.CpModel()
        integer=lambda l,h:M.new_int_var(l,h,'')
        boolean=lambda:M.new_bool_var('')
        add=M.add
    else:
        import highspy as hp
        M=hp.Highs(); M.setOptionValue('output_flag',False); M.setOptionValue('threads',1)
        M.setOptionValue('mip_feasibility_tolerance',1e-8)
        integer=lambda l,h:M.addVariable(lb=l,ub=h,type=hp.HighsVarType.kInteger)
        boolean=lambda:integer(0,1)
        add=M.addConstr
    def word():return [boolean() for _ in range(n)]
    def val(w):return sum((1<<j)*v for j,v in enumerate(w))
    def parity(xs,bit):
        if hybrid:
            M.add_bool_xor(xs if bit else [~xs[0],*xs[1:]])
        else:
            add(sum(xs)==2*integer(0,len(xs)//2)+bit)
    def shift(x,s):
        y=[]
        for i in range(n-s):
            z=boolean();parity([x[i],x[i+s],z],0);y.append(z)
        return y+x[n-s:]
    def mul(w,K):
        y=word();carry=0
        for i in range(0,n,4):
            step=min(4,n-i);mask=(1<<step)-1
            coeff=[((K<<j)>>i)&mask for j in range(min(i+step,n))]
            nxt=integer(0,2*n)
            add(carry+sum(c*v for c,v in zip(coeff,w) if c)==val(y[i:i+step])+(1<<step)*nxt)
            carry=nxt
        return y
    u=word(); uh=word();off=I['offset']
    add(val(u)+off==val(uh)+mod*integer(0,1))
    if I['rounds']==2:
        v,vh=shift(u,a),shift(uh,a)
        y,yh=mul(v,K1),mul(vh,K1)
        if hybrid:
            bound=2*((1<<(n-a))-1)
            d=integer(-bound,bound);wrap=integer(-1,2)
            add(val(vh)-val(v)==off+d-mod*wrap)
            k=K1&m; q0=(k*off)&m
            qmax=(k*bound+2*mod)//mod+1
            add(val(yh)-val(y)==q0+k*d-mod*integer(-qmax,qmax))
    else:y,yh=u,uh
    result=mul(shift(y,b),K2)+mul(shift(yh,b),K2)
    for j,row in enumerate(I['rows']):
        parity([v for i,v in enumerate(result) if row>>i&1],I['t']>>j&1)
    ans=[]; t=time.perf_counter(); count=0; branches=0; status=''
    if cp:
        class CB(cp_model.CpSolverSolutionCallback):
            def on_solution_callback(self):ans.append(sum(self.value(v)<<i for i,v in enumerate(u)))
        s=cp_model.CpSolver()
        s.parameters.num_workers=1; s.parameters.max_time_in_seconds=cap
        s.parameters.enumerate_all_solutions=True
        s.parameters.linearization_level=2
        if engine=='cp-seed':
            M.add_decision_strategy(u,cp_model.CHOOSE_FIRST,cp_model.SELECT_MIN_VALUE)
            s.parameters.search_branching=cp_model.FIXED_SEARCH
            s.parameters.linearization_level=0
        status=s.status_name(s.solve(M,CB())); complete=status in ('OPTIMAL','INFEASIBLE')
        count=s.num_conflicts;branches=s.num_branches
        extra=dict(lp_iterations=s.response_proto.num_lp_iterations,integer_propagations=s.num_integer_propagations)
    else:
        complete=False;extra={}
        while time.perf_counter()-t<cap:
            M.setOptionValue('time_limit',max(0.001,cap-(time.perf_counter()-t)))
            M.run();status=str(M.getModelStatus()).split('.')[-1]
            branches+=max(M.getInfo().mip_node_count,0)
            if status=='kInfeasible':complete=True;break
            if not M.getSolution().value_valid:break
            seed=sum(int(round(M.val(v)))<<i for i,v in enumerate(u)); ans.append(seed)
            add(sum((1-v if (seed>>i)&1 else v) for i,v in enumerate(u))>=1)
            if status!='kOptimal':break
        count=None
    return dict(wall=time.perf_counter()-t,solutions=ans,complete=complete,status=status,branches=branches,conflicts=count,**extra)

def bv(I,engine,cap):
    n=I['n']; mask,a,b=params(n)
    if engine=='z3':
        import z3 as Z
        S=Z.SolverFor('QF_BV');u=Z.BitVec('u',n)
        xor=lambda x,y:x^y; mul=lambda x,y:x*y; add=lambda x,y:x+y
        shr=Z.LShR; extract=lambda v,i:Z.Extract(i,i,v); const=lambda v,k:Z.BitVecVal(v,k)
        assertion=S.add; eq=lambda x,y:x==y; neq=lambda x,y:x!=y
    else:
        import bitwuzla as B
        T=B.TermManager();opt=B.Options();opt.set(B.Option.PRODUCE_MODELS,True)
        S=B.Bitwuzla(T,opt); K=B.Kind
        const=lambda v,k:T.mk_bv_value(T.mk_bv_sort(k),v&((1<<k)-1))
        u=T.mk_const(T.mk_bv_sort(n),'u')
        def op(kind):return lambda x,y:T.mk_term(kind,[x,y])
        xor,mul,add,shr,eq,neq=map(op,[K.BV_XOR,K.BV_MUL,K.BV_ADD,K.BV_SHR,K.EQUAL,K.DISTINCT])
        extract=lambda v,i:T.mk_term(K.BV_EXTRACT,[v],[i,i])
        assertion=S.assert_formula
    def stage(x,s,k):return mul(xor(x,shr(x,const(s,n))),const(k&mask,n))
    def F(x):return stage(stage(x,a,K1) if I['rounds']==2 else x,b,K2)
    x,h=F(u),F(add(u,const(I['offset'],n)));bits=[extract(w,i) for w in (x,h) for i in range(n)]
    for j,row in enumerate(I['rows']):
        terms=[v for i,v in enumerate(bits) if row>>i&1]
        while len(terms)>1:terms=[xor(terms[i],terms[i+1]) for i in range(0,len(terms)-1,2)]+(terms[-1:] if len(terms)%2 else [])
        assertion(eq(terms[0],const(I['t']>>j&1,1)))
    ans=[];checks=[];t=time.perf_counter();deadline=t+cap;status='unknown'
    if engine=='bitwuzla':S.configure_terminator(lambda:time.perf_counter()>deadline)
    while time.perf_counter()<deadline:
        if engine=='z3':
            S.set(timeout=max(1,int(1000*(deadline-time.perf_counter()))))
            status=str(S.check())
            stat=S.statistics()
            checks.append({k:stat.get_key_value(k) for k in stat.keys() if 'conflict' in k or 'decision' in k})
            if status!='sat':break
            seed=S.model()[u].as_long()
        else:
            status=str(S.check_sat())
            checks.append({k:v for k,v in S.statistics().items() if 'conflict' in k or 'decision' in k or 'check_sat' in k})
            if status!='sat':break
            seed=int(S.get_value(u).value(10))
        ans.append(seed);assertion(neq(u,const(seed,n)))
    return dict(wall=time.perf_counter()-t,solutions=ans,complete=status=='unsat',status=status,checks=checks)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('engine');p.add_argument('n',type=int);p.add_argument('trial',type=int);p.add_argument('rounds',type=int);p.add_argument('cap',type=int)
    opt=p.parse_args();i=lookup(opt.n,opt.trial,opt.rounds);t=time.perf_counter()
    run=bv if opt.engine in ('bitwuzla','z3') else cp_or_mip
    v=run(i,opt.engine,opt.cap);v['elapsed']=time.perf_counter()-t
    found=sorted(v['solutions']);ref=i['oracle']
    assert len(set(found))==len(found) and set(found)<=set(ref) and (not v['complete'] or found==ref),(v,ref)
    v.update(vars(opt),oracle=ref)
    print(json.dumps(v))
if __name__=='__main__':main()
