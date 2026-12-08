// XOR elimination and exact projected AND-domain propagation, single CPU thread.
#include "native.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <vector>
using namespace std;
constexpr int words=packed?9:4;
using Row=array<U,words>;
struct Circuit{
    int n,dim,ng,nc;
    vector<Row> base;
    vector<array<int,7>> gates;
    vector<vector<pair<int,int>>> uses;
    vector<array<U,4>> offsets;
    vector<int> candidates,order;
    vector<array<U,10>> coords;
    int masks[8][2]{};
    Circuit(string schedule){
        string name=packed?"packed":"full";
        ifstream f(name+".model"),off(name+".offset"),ord(schedule),raw(schedule+".coords");
        if(!(f>>n>>dim>>ng>>nc) || !off || !ord || !raw || dim>64*words) throw runtime_error("model/schedule missing");
        base.resize(n);gates.resize(ng);uses.resize(n);offsets.resize(n);
        string line;getline(f,line);
        for(int j=0;j<dim;j++){
            getline(f,line);istringstream in(line);
            for(int i;in>>i;)base[i][j/64]|=U(1)<<(j%64);
        }
        for(int k=0;k<ng;k++)for(int j=1;j<8;j++){
            int i;f>>i;gates[k][j-1]=i;uses[i].emplace_back(k,j);
        }
        for(auto& a:offsets)for(U& v:a)off>>v;
        candidates.resize(nc);for(int& i:candidates)f>>i;
        for(int v;ord>>v;)order.push_back(v);
        coords.resize(order.size());for(auto& a:coords)for(U& v:a)raw>>v;
        if(!raw)throw runtime_error("schedule coordinates mismatch");
        int t=0;
        for(int p:{0,1,2,7}){
            for(int j=1;j<8;j++)masks[j][popcount(unsigned(j&p))&1]|=1<<t;
            t++;
        }
    }
};
struct Instance{
    array<U,4> out{};
    Wide transcript=0;
    vector<uint8_t> phase;
    Instance(const Circuit& m,State s,bool label=false){
        if(label){
            if constexpr(packed){
                for(int k:{0,2}){
                    U l=s[k/2];
                    if(!(l&1))throw invalid_argument("odd labels required");
                    out[k]=((l>>32)+((l>>31)&1))<<32;
                    out[k+1]=l<<32;
                }
            }else{out[0]=s[0];out[1]=s[1];}
        }else{
            U raw[10]{s[0],s[1]};
            for(int k=0;k<(packed?4:2);k++){
                auto r=step(s);raw[2+2*k]=r.ca;raw[3+2*k]=r.cb;
                out[k]=r.out& (packed?(~U(0)<<(32+(k%2))):~U(0));
            }
            for(size_t d=0;d<m.order.size();d++){
                int b=0;for(int j=0;j<10;j++)b^=popcount(raw[j]&m.coords[d][j]);
                transcript|=Wide(b&1)<<d;
            }
        }
        phase.resize(m.n);
        for(int i=0;i<m.n;i++)for(int j=0;j<4;j++)phase[i]^=popcount(out[j]&m.offsets[i][j])&1;
    }
};
struct Space{
    const Circuit* m;
    vector<Row> rows;
    array<Row,words*64> piv{};
    array<uint8_t,words*64> rhs{};
    array<int,words*64> head;
    vector<int16_t> lead,link;
    vector<uint8_t> phase,domain;
    vector<pair<int,int>> todo;
    bool valid=true;
    int rank=0;
    Space(const Circuit& model,const Instance& ins):m(&model),rows(m->base),lead(m->n),link(m->n),phase(ins.phase),domain(m->ng,15){
        head.fill(-1);
        for(int i=0;i<m->n;i++)watch(i,words-1);
        close();
    }
    void notify(int i){
        for(auto [g,j]:m->uses[i]){
            int old=domain[g],fresh=old & m->masks[j][phase[i]];
            if(old==fresh)continue;
            if(!fresh){valid=false;return;}
            domain[g]=fresh;
            for(int k=1;k<8;k++){
                int mask=m->masks[k][1];
                if((old&mask) && !(fresh&mask))todo.emplace_back(m->gates[g][k-1],0);
                if((old&~mask) && !(fresh&~mask))todo.emplace_back(m->gates[g][k-1],1);
            }
        }
    }
    void watch(int i,int j){
        auto& row=rows[i];
        for(;j>=0;j--){
            while(row[j]){
                int p=j*64+63-countl_zero(row[j]);
                if(!piv[p][j]){
                    lead[i]=p;link[i]=head[p];head[p]=i;return;
                }
                for(int t=0;t<=j;t++)row[t]^=piv[p][t];
                phase[i]^=rhs[p];
            }
        }
        lead[i]=-1;notify(i);
    }
    void close(){
        while(valid && !todo.empty()){
            auto [i,b]=todo.back();todo.pop_back();
            int p=lead[i];
            if(p<0){if(phase[i]!=b)valid=false; continue;}
            rank++;piv[p]=rows[i];rhs[p]=phase[i]^b;
            int a=head[p];head[p]=-1;
            while(a>=0 && valid){int next=link[a];watch(a,p/64);a=next;}
        }
    }
    void fix(int i,int b){todo.emplace_back(i,b);close();}
    State solution()const{
        State s{};
        for(int j=0;j<64;j++)for(int w=0;w<2;w++){
            int i=m->candidates[5*j+w];
            if(lead[i]>=0)throw runtime_error("incomplete schedule");
            s[w]|=U(phase[i])<<j;
        }
        return s;
    }
};
void validate(const Instance& ins,State s){
    for(int k=0;k<(packed?4:2);k++){
        U mask=packed?(~U(0)<<(32+(k%2))):~U(0);
        if((step(s).out^ins.out[k])&mask)throw runtime_error("invalid reported state");
    }
}
Count dfs(const Instance& ins,const Space& space,int d,set<State>& found){
    if(!space.valid)return 1;
    auto& order=space.m->order;
    while(d<int(order.size()) && space.lead[order[d]]<0)d++;
    if(d==int(order.size())){
        auto s=space.solution();validate(ins,s);
        if(!found.insert(s).second)throw runtime_error("repeated transcript");
        return 1;
    }
    Count nodes=1;
    for(int b:{0,1}){
        Space child=space;child.fix(order[d],b);nodes+=dfs(ins,child,d+1,found);
    }
    return nodes;
}
double stochastic(const Space& root,int cap,mt19937_64& rng){
    vector<Space> states{root};
    double units=1,nodes=1;
    for(int v:root.m->order){
        vector<Space> next;
        next.reserve(2*states.size());
        for(auto& st:states){
            if(st.lead[v]<0){next.push_back(std::move(st));continue;}
            nodes+=2*units;
            for(int b:{0,1}){
                Space child=(b==0?st:std::move(st));
                child.fix(v,b);
                if(child.valid)next.push_back(std::move(child));
            }
        }
        if(next.size()>size_t(cap)){
            units*=double(next.size())/cap;
            for(int i=0;i<cap;i++){
                uniform_int_distribution<int> dist(i,int(next.size())-1);
                int j=dist(rng);if(j!=i)swap(next[i],next[j]);
            }
            next.erase(next.begin()+cap,next.end());
        }
        states=std::move(next);
        if(states.empty())break;
    }
    return nodes;
}
struct Split{
    vector<Space> children;
    int calls=0;
};
Split split(const Space& st,int span){
    Split result;
    double quality=-1;
    for(int v:st.m->order){
        if(st.lead[v]<0)continue;
        double score=0;
        vector<Space> pair;
        pair.reserve(2);
        for(int b:{0,1}){
            pair.push_back(st);
            auto& child=pair.back();child.fix(v,b);
            if(!child.valid){score+=1;continue;}
            int extra=child.rank-st.rank-1;
            score+=1.-1./(1.+extra*.18);
        }
        result.calls+=2;
        if(score>quality){quality=score;result.children=std::move(pair);}
        if(result.calls>=2*span)break;
    }
    return result;
}
Count adaptive_dfs(const Instance& ins,const Space& st,int span,Count& calls,set<State>& found){
    if(!st.valid)return 1;
    auto branch=split(st,span);calls+=branch.calls;
    if(branch.children.empty()){
        State s=st.solution();validate(ins,s);
        if(!found.insert(s).second)throw runtime_error("repeated state");
    }
    Count n=1;
    for(auto& child:branch.children)n+=adaptive_dfs(ins,child,span,calls,found);
    return n;
}
double adaptive(const Space& root,int cap,int span,mt19937_64& rng,double& calls){
    vector<Space> states{root};
    double units=1,nodes=1;
    while(!states.empty()){
        vector<Space> next;next.reserve(2*states.size());
        for(auto& st:states){
            auto branch=split(st,span);calls+=branch.calls*units;
            if(branch.children.empty())continue;
            nodes+=2*units;
            for(auto& child:branch.children)if(child.valid)next.push_back(std::move(child));
        }
        if(next.size()>size_t(cap)){
            units*=double(next.size())/cap;
            for(int i=0;i<cap;i++){
                uniform_int_distribution<int> dist(i,int(next.size())-1);
                int j=dist(rng);if(j!=i)swap(next[i],next[j]);
            }
            next.erase(next.begin()+cap,next.end());
        }
        states=std::move(next);
    }
    return nodes;
}
void train_order(const Circuit& m,int cap,int span,U seed,const char* output){
    mt19937_64 rng(seed);
    vector<Space> states;
    for(int i=0;i<cap;i++)states.emplace_back(m,Instance(m,{rng(),rng()}));
    auto remaining=m.order;
    ofstream out(output);
    while(!remaining.empty()){
        int best=0;double low=1e30;
        for(int i=0;i<min(span,(int)remaining.size());i++){
            int v=remaining[i];double score=0;
            for(const auto& st:states){
                if(st.lead[v]<0){score+=1;continue;}
                for(int b:{0,1}){
                    Space child=st;child.fix(v,b);
                    if(!child.valid)continue;
                    int gained=0;
                    for(int w:remaining)gained+=(st.lead[w]>=0 && child.lead[w]<0);
                    score+=exp2(-.65*(gained-1)) / (1.+.12*(child.rank-st.rank-1));
                }
            }
            if(score<low){low=score;best=i;}
        }
        int v=remaining[best];out<<v<<' ';remaining.erase(remaining.begin()+best);
        vector<Space> children;children.reserve(2*states.size());
        for(auto& st:states){
            if(st.lead[v]<0){children.push_back(std::move(st));continue;}
            for(int b:{0,1}){
                Space ch=st;ch.fix(v,b);
                if(ch.valid)children.push_back(std::move(ch));
            }
        }
        shuffle(children.begin(),children.end(),rng);
        if((int)children.size()>cap)children.erase(children.begin()+cap,children.end());
        states=std::move(children);
    }
    out<<'\n';
}
int main(int argc,char**argv)try{
    if(argc<3)throw invalid_argument("conditional schedule solve|sample|adapt|check|fiber|bench ...");
    Circuit model(argv[1]);
    if(string(argv[2])=="train"){
        if(argc!=7)throw invalid_argument("train particles span seed destination");
        train_order(model,stoi(argv[3]),stoi(argv[4]),stoull(argv[5]),argv[6]);return 0;
    }
    if(string(argv[2])=="state-mask"){
        if(argc!=9)throw invalid_argument("state-mask output0 output1 loMask hiMask lo hi");
        State label{stoull(argv[3],nullptr,0),stoull(argv[4],nullptr,0)};
        Instance ins(model,label,true);Space st(model,ins);
        for(int w=0;w<2;w++){
            U mask=stoull(argv[5+w],nullptr,0),value=stoull(argv[7+w],nullptr,0);
            for(int j=0;j<64;j++)if((mask>>j)&1)st.fix(model.candidates[5*j+w],(value>>j)&1);
        }
        set<State> found;Count calls=0,nodes=adaptive_dfs(ins,st,10,calls,found);
        for(auto [l,h]:found)cout<<hex<<l<<" "<<h<<dec<<"\n";
        cout<<"nodes "<<decimal(nodes)<<" solutions "<<found.size()<<" closure_calls "<<decimal(calls)<<"\n";return 0;
    }
    if(string(argv[2])=="solve"){
        if(argc!=5 && argc!=9)throw invalid_argument("solve output0 output1 [pins low high span]");
        State label{stoull(argv[3],nullptr,0),stoull(argv[4],nullptr,0)};
        Instance ins(model,label,true);Space st(model,ins);
        int pins=argc==9?stoi(argv[5]):0,span=argc==9?stoi(argv[8]):10;
        if(pins<0 || pins>int(model.order.size()) || span<1)throw invalid_argument("bad solve bounds");
        Wide prefix=argc==9?stoull(argv[6],nullptr,0)|(Wide(stoull(argv[7],nullptr,0))<<64):0;
        for(int d=0;d<pins && st.valid;d++)st.fix(model.order[d],(prefix>>d)&1);
        set<State> found;Count calls=0;Count nodes=adaptive_dfs(ins,st,span,calls,found);
        for(auto [l,h]:found)cout<<hex<<l<<" "<<h<<dec<<"\n";
        cout<<"nodes "<<decimal(nodes)<<" solutions "<<found.size()<<" closure_calls "<<decimal(calls)<<"\n";
        return 0;
    }
    if(argc!=6 && argc!=7)throw invalid_argument("schedule sample|check|fiber pairs particles|freeBits seed [span]");
    int pairs=stoi(argv[3]),size=stoi(argv[4]);
    mt19937_64 states(stoull(argv[5])),rng(stoull(argv[5])^0x12ab82fc99ULL);
    if(string(argv[2])=="audit") cout<<"pair,exact_nodes,replicate_mean,standard_error\n";
    else cout<<"pair,lo,hi,nodes,seconds,solutions,closure_calls\n";
    for(int i=0;i<pairs;i++){
        State plant{states(),states()};Instance ins(model,plant);Space root(model,ins);
        Space proof=root;
        for(int d=0;d<int(model.order.size());d++)proof.fix(model.order[d],(ins.transcript>>d)&1);
        if(!proof.valid || proof.solution()!=plant)throw logic_error("planted path failed");
        auto start=chrono::steady_clock::now();double nodes,calls=0;set<State> found;
        if(string(argv[2])=="audit"){
            int depth=int(model.order.size())-size;
            if(depth<0 || size<0)throw invalid_argument("invalid audit tail");
            for(int d=0;d<depth;d++)root.fix(model.order[d],(ins.transcript>>d)&1);
            Count work=0,exact=adaptive_dfs(ins,root,10,work,found);
            double sum=0,squares=0;
            for(int rep=0;rep<32;rep++){double calls=0,x=adaptive(root,12,10,rng,calls);sum+=x;squares+=x*x;}
            double avg=sum/32;
            cout<<setprecision(12)<<i<<","<<decimal(exact)<<","<<avg<<","<<sqrt(max(0.,squares/32-avg*avg)/31)<<endl;
            continue;
        }else if(string(argv[2])=="fiber"){
            if(size<0 || size>20)throw invalid_argument("free bits out of range");
            array<int,128> bits;std::iota(bits.begin(),bits.end(),0);shuffle(bits.begin(),bits.end(),rng);
            for(int j=size;j<128;j++){
                int t=bits[j];root.fix(model.candidates[(t%64)*5+t/64],(plant[t/64]>>(t%64))&1);
            }
            Count work=0;nodes=adaptive_dfs(ins,root,argc==7?stoi(argv[6]):10,work,found);calls=work;
            set<State> brute;
            for(int z=0;z<(1<<size);z++){
                State s=plant;
                for(int j=0;j<size;j++)if(z>>j&1)s[bits[j]/64]^=U(1)<<(bits[j]%64);
                State t=s;bool ok=true;
                for(int k=0;k<(packed?4:2);k++){
                    U mask=packed?(~U(0)<<(32+(k%2))):~U(0);
                    if((step(t).out^ins.out[k])&mask){ok=false;break;}
                }
                if(ok)brute.insert(s);
            }
            if(found!=brute || !found.contains(plant))throw runtime_error("exhaustive native state fiber mismatch");
        }else if(string(argv[2])=="check" || string(argv[2])=="bench"){
            int depth=int(model.order.size())-size;
            if(depth<0 || size<0)throw invalid_argument("invalid free bits");
            for(int d=0;d<depth;d++)root.fix(model.order[d],(ins.transcript>>d)&1);
            if(argc==7){Count work=0;nodes=adaptive_dfs(ins,root,stoi(argv[6]),work,found);calls=work;}
            else nodes=dfs(ins,root,depth,found);
            if(!found.contains(plant))throw logic_error("missing planted solution");
        }else if(string(argv[2])=="sample" && size>0)nodes=stochastic(root,size,rng);
        else if(string(argv[2])=="adapt" && size>0)nodes=adaptive(root,size,stoi(argv[6]),rng,calls);
        else throw invalid_argument("invalid sampling");
        cout<<setprecision(15)<<i<<","<<plant[0]<<","<<plant[1]<<","<<nodes<<","<<chrono::duration<double>(chrono::steady_clock::now()-start).count()<<","<<found.size()<<","<<calls<<endl;
    }
}catch(const exception& e){cerr<<e.what()<<"\n";return 1;}
