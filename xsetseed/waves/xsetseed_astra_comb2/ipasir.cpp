#include "cadical195.hpp"
#include "incremental.h"
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <set>
#include <string>
#include <sys/resource.h>
using U=uint64_t;using W=__uint128_t;
using namespace CaDiCaL195;
int read_int(){int x;if(scanf("%d",&x)!=1)std::exit(2);return x;}
std::vector<int> read_vec(int k){std::vector<int> out;while(k--)out.push_back(read_int());return out;}
using Row=LinearRow;
struct Deadline:Terminator{
    std::clock_t start;double seconds;
    bool terminate() override{return double(std::clock()-start)/CLOCKS_PER_SEC>=seconds;}
};
struct Unit{int lit;std::vector<int> reason;int round=-1;};
struct Theory:ExternalPropagator{
    int n,vars,stride=1;bool watch_dp=true,use_dp=true,incremental=false,minimize=false;std::array<CachedRound,2> reason_cache;std::vector<int> origin;U minimized=0,removed=0,reason_tests=0;ReversibleGauss cache;std::array<CachedRound,2> cached_round;
    std::array<Round,2> rounds;std::vector<Row> rows;std::vector<int> outs;
    std::array<std::vector<int>,3> scope;
    std::vector<unsigned> related;
    std::vector<int8_t> assignment,fixed;
    std::vector<int> trail;std::vector<size_t> level;
    unsigned dirty=7;std::array<U,3> waits{};
    std::vector<Unit> queue;std::vector<std::vector<int>> reasons;
    std::vector<int> external;bool pending=false;
    size_t external_pos=0,reason_pos=0;
    U calls=0,dp_calls=0,gj_calls=0,dp_units=0,gj_units=0,dp_conf=0,gj_conf=0,model_reject=0,reason_requests=0;
    void init(Solver& s){
        related.assign(vars+1,0);assignment.assign(vars+1,-1);fixed.assign(vars+1,0);reasons.resize(2*vars+2);origin.assign(2*vars+2,-1);
        for(int k=0;k<2;k++)if(watch_dp){
            std::set<int> z;
            for(auto& w:rounds[k].vars)for(int l:w)z.insert(abs(l));
            scope[k]={z.begin(),z.end()};
        }
        scope[2]=outs;
        for(int k=0;k<3;k++)for(int v:scope[k])related[abs(v)]|=1u<<k;
        if(incremental){cache.init(rows);for(int k=0;k<2;k++){cached_round[k].init(rounds[k]);if(minimize)reason_cache[k].init(rounds[k]);}}
        s.connect_external_propagator(this);
        for(int v=1;v<=vars;v++)if(related[v])s.add_observed_var(v);
        assignment[1]=1;fixed[1]=1;
    }
    void notify_assignment(int l,bool permanent) override{
        int v=abs(l);if(permanent)fixed[v]=1;
        if(assignment[v]>=0)return;
        assignment[v]=l>0;trail.push_back(v);dirty|=related[v];
    }
    void notify_new_decision_level() override{level.push_back(trail.size());}
    void notify_backtrack(size_t to) override{
        while(level.size()>to){
            while(trail.size()>level.back()){
                int v=trail.back();trail.pop_back();
                if(!fixed[v]){assignment[v]=-1;dirty|=related[v];}
            }
            level.pop_back();
        }
        queue.clear();
        // A pending conflict clause remains globally valid after backtracking.
    }
    std::vector<int> antecedents(const std::vector<int>& vars) const{
        std::vector<int> c;
        for(int x:vars){int i=abs(x);if(assignment[i]>=0 && i!=1)c.push_back(assignment[i]?-i:i);}
        return c;
    }
    std::vector<int> row_reason(W bits,int unit=0) const{
        std::vector<int> c;if(unit)c.push_back(unit);
        while(bits){
            U l=U(bits);int i=l?std::countr_zero(l):64+std::countr_zero(U(bits>>64));bits&=bits-1;
            int v=abs(outs[i]);if(assignment[v]>=0)c.push_back(assignment[v]?-v:v);
        }
        return c;
    }
    void fail(std::vector<int> c){pending=true;external=std::move(c);external_pos=0;queue.clear();}
    void gauss(){
        ++gj_calls;
        W known=0,val=0;
        for(int j=0;j<2*n;j++){
            int l=outs[j],v=assignment[abs(l)];
            if(v>=0){known|=W(1)<<j;val|=W(v^(l<0))<<j;}
        }
        std::vector<Equation> tab;tab.reserve(n);
        if(!incremental){
        for(auto r:rows){W z=r.mask&val;tab.push_back({r.mask&~known,r.mask,bool(r.b^(std::popcount(U(z)^U(z>>64))&1))});}
        int p=0;
        for(int j=0;j<2*n && p<n;j++){
            int k=p;while(k<n && !(tab[k].unknown>>j&1))k++;
            if(k==n)continue;
            std::swap(tab[p],tab[k]);
            for(int i=0;i<n;i++)if(i!=p && (tab[i].unknown>>j&1)){
                tab[i].unknown^=tab[p].unknown;tab[i].original^=tab[p].original;tab[i].b^=tab[p].b;
            }
            p++;
        }
        }
        const auto& active=incremental?cache.restrict_to(known,val):tab;
        for(auto x:active){
            if(!x.unknown){if(x.b){++gj_conf;fail(row_reason(x.original));return;}continue;}
            if(x.unknown&(x.unknown-1))continue;
            U lo=U(x.unknown);int i=lo?std::countr_zero(lo):64+std::countr_zero(U(x.unknown>>64));
            int l=x.b?outs[i]:-outs[i];queue.push_back({l,row_reason(x.original&known,l)});++gj_units;
        }
    }
    void shorten(std::vector<int>& clause,int protected_lit,int k){
        if(!minimize || clause.size()<12)return;
        std::vector<int8_t> local(vars+1,-1);local[1]=1;
        for(int l:clause)local[abs(l)]=l<0;
        size_t chunk=(clause.size()+3)/4;
        size_t initial=clause.size();
        for(size_t i=0;i<initial;i+=chunk){
            size_t end=std::min(i+chunk,initial);
            for(size_t j=i;j<end;j++){int l=clause[j];if(l!=protected_lit)local[abs(l)]=-1;}
            std::vector<int> unused;++reason_tests;
            if(reason_cache[k].propagate(local,unused,false)){
                for(size_t j=i;j<end;j++){int l=clause[j];if(l!=protected_lit)local[abs(l)]=l<0;}
            }else{
                for(size_t j=i;j<end;j++)if(clause[j]!=protected_lit)clause[j]=0;
            }
        }
        clause.erase(std::remove(clause.begin(),clause.end(),0),clause.end());
        minimized++;removed+=initial-clause.size();
    }
    void dp(int k){
        ++dp_calls;auto work=assignment;std::vector<int> units;
        if(!(incremental?cached_round[k].propagate(work,units):rounds[k].propagate(work,units))){++dp_conf;auto c=antecedents(scope[k]);shorten(c,0,k);fail(std::move(c));return;}
        if(units.empty())return;
        auto cause=antecedents(scope[k]);
        for(int u:units){auto c=cause;c.push_back(u);queue.push_back({u,std::move(c),k});++dp_units;}
    }
    int get_unit(){
        while(!queue.empty()){
            Unit u=std::move(queue.back());queue.pop_back();int val=assignment[abs(u.lit)];
            if(val>=0){if(val!=(u.lit>0)){fail(std::move(u.reason));return 0;}continue;}
            int i=abs(u.lit)*2+(u.lit<0);reasons[i]=std::move(u.reason);origin[i]=u.round;
            return u.lit;
        }
        return 0;
    }
    int cb_propagate() override{
        ++calls;
        if(pending)return 0;
        if(int l=get_unit())return l;
        if(pending)return 0;
        if(dirty&4){dirty&=~4u;gauss();if(pending)return 0;if(int l=get_unit())return l;}
        for(int k=0;k<2 && !pending && use_dp;k++)if(dirty&(1u<<k)){
            dirty&=~(1u<<k);
            if(waits[k]++%stride)continue;
            dp(k);if(pending)return 0;if(int l=get_unit())return l;
        }
        return 0;
    }
    bool cb_check_found_model(const std::vector<int>& model) override{
        std::vector<int8_t> full(vars+1,-1);for(int l:model)full[abs(l)]=l>0;
        W x=0;for(int j=0;j<2*n;j++)x|=W(full[abs(outs[j])]^(outs[j]<0))<<j;
        for(auto r:rows){
            W z=x&r.mask;
            if((std::popcount(U(z)^U(z>>64))&1)==r.b)continue;
            std::vector<int> clause;
            for(int j=0;j<2*n;j++)if(r.mask>>j&1){
                int v=abs(outs[j]);clause.push_back(full[v]?-v:v);
            }
            ++model_reject;fail(std::move(clause));return false;
        }
        return true;
    }
    int cb_add_reason_clause_lit(int l) override{
        int i=abs(l)*2+(l<0);auto& c=reasons[i];
        if(!reason_pos && origin[i]>=0){shorten(c,l,origin[i]);origin[i]=-1;}
        if(reason_pos==c.size()){reason_pos=0;++reason_requests;return 0;}
        return c[reason_pos++];
    }
    bool cb_has_external_clause() override{return pending;}
    int cb_add_external_clause_lit() override{
        if(external_pos<external.size())return external[external_pos++];
        pending=false;external_pos=0;return 0;
    }
};
int main(int argc,char**argv){
    Solver s;Theory t;Deadline timer;std::string mode=argv[1];timer.seconds=std::stod(argv[2]);
    t.minimize=mode=="up-reasons";t.incremental=mode=="up-incremental" || t.minimize;t.watch_dp=mode!="up-linear";t.use_dp=mode!="up-linear" && mode!="up-observed";t.stride=mode=="up-sparse"?16:1;
    t.n=read_int();t.vars=read_int();int clauses=read_int();s.set("quiet",1);s.reserve(t.vars);
    for(int i=0;i<clauses;i++){int z=read_int();while(z--)s.add(read_int());s.add(0);}
    auto seeds=read_vec(t.n);
    for(auto& r:t.rounds){r.n=t.n;r.s=read_int();for(auto& w:r.vars)w=read_vec(t.n);}
    t.outs=read_vec(2*t.n);
    for(int i=0;i<t.n;i++){U l,h;int rhs;if(scanf("%lu%lu%d",&l,&h,&rhs)!=3)return 2;t.rows.push_back({(W(h)<<t.n)|l,bool(rhs)});}
    t.init(s);s.connect_terminator(&timer);
    auto wall=std::chrono::steady_clock::now();timer.start=std::clock();bool complete=false;std::vector<U> answers;
    while(!timer.terminate()){
        int res=s.solve();if(res==20){complete=true;break;}if(res==0)break;
        U seed=0;for(int i=0;i<t.n;i++)seed|=U(s.val(seeds[i])>0)<<i;
        answers.push_back(seed);
        for(int i=0;i<t.n;i++)s.add(seed>>i&1?-seeds[i]:seeds[i]);s.add(0);
    }
    rusage usage{};getrusage(RUSAGE_SELF,&usage);
    printf("{\"complete\":%s,\"seconds\":%.9f,\"cpu\":%.9f,\"conflicts\":%ld,\"decisions\":%ld,\"propagations\":%ld,\"rss_kib\":%ld,\"callbacks\":%lu,\"automaton_calls\":%lu,\"external_gauss_calls\":%lu,\"automaton_units\":%lu,\"external_gauss_units\":%lu,\"automaton_conflicts\":%lu,\"gauss_conflicts\":%lu,\"model_rejects\":%lu,\"reason_requests\":%lu,\"solutions\":[",complete?"true":"false",std::chrono::duration<double>(std::chrono::steady_clock::now()-wall).count(),double(std::clock()-timer.start)/CLOCKS_PER_SEC,s.conflicts(),s.decisions(),s.propagations(),usage.ru_maxrss,t.calls,t.dp_calls,t.gj_calls,t.dp_units,t.gj_units,t.dp_conf,t.gj_conf,t.model_reject,t.reason_requests);
    for(size_t i=0;i<answers.size();i++)printf("%s%lu",i?",":"",answers[i]);
    printf("],\"minimized_reasons\":%lu,\"removed_reason_literals\":%lu,\"reason_tests\":%lu",t.minimized,t.removed,t.reason_tests);
    printf(",\"gj_assignments\":%lu,\"gj_rollbacks\":%lu,\"columns_rebuilt\":%lu,\"columns_reused\":%lu}\n",t.cache.pushes,t.cache.pops,t.cached_round[0].rebuilt+t.cached_round[1].rebuilt,t.cached_round[0].reused+t.cached_round[1].reused);
    s.disconnect_external_propagator();s.disconnect_terminator();
}
