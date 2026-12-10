#include "cryptominisat.h"
#include "automaton.h"
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <sys/resource.h>
using namespace CMSat;
using U=uint64_t;
using Wide=__uint128_t;
struct Row{Wide a;bool b;};
int integer(){int v;if(scanf("%d",&v)!=1)std::exit(2);return v;}
Lit literal(int x){return Lit(abs(x)-1,x<0);}
int outer(Lit l){return (int(l.var())+1)*(l.sign()?-1:1);}
std::vector<int> ints(int z){std::vector<int> r;while(z--)r.push_back(integer());return r;}
std::vector<Lit> convert(const std::vector<int>& xs){std::vector<Lit> r;for(auto v:xs)r.push_back(literal(v));return r;}
struct Hybrid {
    int n,nvars,depth;double budget;bool theory,verbose=false,done=true;
    SATSolver sat;std::vector<int> seed,output;std::vector<std::vector<int>> orders;
    std::vector<Row> rows;
    std::array<Round,2> rounds;
    std::vector<U> answers;
    std::clock_t start;
    U nodes=0,leaves=0,theory_calls=0,theory_conf=0,gu=0,au=0,probes=0,bc_conf=0;
    bool expired(){return double(std::clock()-start)/CLOCKS_PER_SEC>=budget;}
    bool gauss(std::vector<int8_t>& state,std::vector<int>& units){
        auto r=rows;Wide known=0,val=0;
        for(int j=0;j<2*n;j++){int v=output[j],a=state[abs(v)];if(a>=0){known|=Wide(1)<<j;val|=Wide(a^(v<0))<<j;}}
        for(auto& x:r){Wide u=x.a&val;x.b^=std::popcount(U(u)^U(u>>64))&1;x.a&=~known;}
        int k=0;
        for(int j=0;j<2*n && k<n;j++){
            int t=k;while(t<n && !(r[t].a>>j&1))t++;
            if(t==n)continue;
            std::swap(r[t],r[k]);
            for(int i=0;i<n;i++)if(i!=k && (r[i].a>>j&1)){r[i].a^=r[k].a;r[i].b^=r[k].b;}
            k++;
        }
        for(auto x:r){
            if(!x.a){if(x.b)return false;continue;}
            if(x.a&(x.a-1))continue;
            int j=U(x.a)?std::countr_zero(U(x.a)):64+std::countr_zero(U(x.a>>64));
            int v=output[j],b=int(x.b)^(v<0);
            if(state[abs(v)]>=0){if(state[abs(v)]!=b)return false;continue;}
            state[abs(v)]=b; units.push_back(b?abs(v):-abs(v));
        }
        return true;
    }
    bool snapshot(std::vector<Lit>& prefix,std::vector<int8_t>& state){
        std::vector<Lit> implied;
        if(!sat.implied_by(prefix,implied)){bc_conf++;return false;}
        auto root=sat.get_zero_assigned_lits();
        state.assign(nvars+1,-1);state[1]=1;
        for(const auto* group:{&implied,&root,&prefix})for(auto l:*group)state[l.var()+1]=!l.sign();
        return true;
    }
    std::vector<Lit> guard(const std::vector<Lit>& prefix){
        std::vector<Lit> c;for(auto l:prefix)c.push_back(~l);return c;
    }
    void search(std::vector<Lit>& p){
        if(expired()){done=false;return;}
        ++nodes;
        std::vector<int8_t> state;
        if(!snapshot(p,state))return;
        if(theory){
            for(int it=0;it<4;it++){
                bool ok=true;std::vector<int> units;
                for(auto& round:rounds){
                    ++theory_calls;
                    if(!round.propagate(state,units)){ok=false;break;}
                }
                au+=units.size();auto pre=units.size();
                if(ok)ok=gauss(state,units);
                gu+=units.size()-pre;
                if(!ok){++theory_conf;sat.add_clause(guard(p));return;}
                if(units.empty())break;
                auto c=guard(p);c.push_back(lit_Undef);
                for(int u:units){c.back()=literal(u);sat.add_clause(c);}
                if(!snapshot(p,state))return;
            }
        }
        if(int(p.size())<depth){
            std::vector<int> candidates;
            for(auto& list:orders){
                for(int x:list)if(state[abs(x)]<0){
                    if(std::find(candidates.begin(),candidates.end(),abs(x))==candidates.end())candidates.push_back(abs(x));
                    break;
                }
            }
            int chosen=0;double best=-1;
            for(int x:candidates){
                double score[2];
                for(int i=0;i<2;i++){
                    p.push_back(literal(i?x:-x));std::vector<Lit> im;
                    ++probes;score[i]=sat.implied_by(p,im)?1+im.size():2.*nvars;
                    p.pop_back();
                }
                double s=score[0]*score[1];if(s>best){best=s;chosen=x;}
            }
            if(chosen){
                for(int x:{-chosen,chosen}){
                    p.push_back(literal(x));search(p);p.pop_back();if(!done)break;
                }
                return;
            }
        }
        ++leaves;
        while(!expired()){
            sat.set_max_time(std::max(.001,budget-double(std::clock()-start)/CLOCKS_PER_SEC));
            auto res=sat.solve(&p);
            if(res==l_False)return;
            if(res==l_Undef)break;
            std::vector<Lit> block;U u=0;
            for(int j=0;j<n;j++){
                auto l=literal(seed[j]);auto val=sat.get_model()[l.var()];if(val==l_Undef)std::exit(3);
                bool b=(val==l_True)^l.sign();u|=U(b)<<j;block.push_back(b?~l:l);
            }
            answers.push_back(u);sat.add_clause(block);
        }
        done=false;
    }
    void run(){
        n=integer();nvars=integer();int clauses=integer(),xors=integer();depth=integer();
        if(verbose)sat.set_verbosity(2);
        sat.set_allow_otf_gauss();sat.set_min_matrix_rows(2);sat.set_max_num_matrices(10);sat.set_option("autodisablegauss","0");
        sat.set_no_bve();sat.set_no_simplify();sat.set_no_equivalent_lit_replacement();
        sat.new_vars(nvars);
        while(clauses--)sat.add_clause(convert(ints(integer())));
        while(xors--){int z=integer(),r=integer();sat.add_xor_clause(convert(ints(z)),r);}
        seed=ints(n);
        for(auto& r:rounds){r.n=n;r.s=integer();for(auto& w:r.vars)w=ints(n);}
        output=ints(2*n);
        for(int i=0;i<n;i++){U lo,hi;int b;if(scanf("%lu%lu%d",&lo,&hi,&b)!=3)std::exit(2);rows.push_back({(Wide(hi)<<n)|lo,bool(b)});}
        int groups=integer();while(groups--)orders.push_back(ints(integer()));
        auto wall=std::chrono::steady_clock::now();start=std::clock();std::vector<Lit> p;search(p);
        rusage usage{};getrusage(RUSAGE_SELF,&usage);
        printf("{\"complete\":%s,\"seconds\":%.9f,\"cpu\":%.9f,\"conflicts\":%lu,\"decisions\":%lu,\"propagations\":%lu,\"rss_kib\":%ld,\"nodes\":%lu,\"leaves\":%lu,\"automaton_calls\":%lu,\"external_conflicts\":%lu,\"automaton_units\":%lu,\"external_gauss_units\":%lu,\"probes\":%lu,\"bc_conflicts\":%lu,\"solutions\":[",done?"true":"false",std::chrono::duration<double>(std::chrono::steady_clock::now()-wall).count(),double(std::clock()-start)/CLOCKS_PER_SEC,sat.get_sum_conflicts(),sat.get_sum_decisions(),sat.get_sum_propagations(),usage.ru_maxrss,nodes,leaves,theory_calls,theory_conf,au,gu,probes,bc_conf);
        for(size_t j=0;j<answers.size();j++)printf("%s%lu",j?",":"",answers[j]);puts("]}");
    }
};
int main(int argc,char** argv){Hybrid h;h.budget=std::stod(argv[2]);h.verbose=std::string(argv[1])=="nativeaudit";h.theory=std::string(argv[1])!="lookahead";h.run();}
