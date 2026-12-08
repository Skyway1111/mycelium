#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>
using namespace std;
#ifdef PACKED
constexpr int words=9;
const char* file="packed.model";
#else
constexpr int words=4;
const char* file="full.model";
#endif
using Row=array<uint64_t,words>;
int leading(const Row& r) {
    for(int i=words-1;i>=0;--i) if(r[i]) return 64*i+63-countl_zero(r[i]);
    return -1;
}
struct Model {
    int n, dim, ng, nc;
    vector<Row> rows;
    vector<array<int,7>> gates;
    vector<vector<int>> uses;
    vector<int> candidates, orig;
    Model(){
        ifstream f(file); f>>n>>dim>>ng>>nc;
        if(!dim || dim>64*words) throw runtime_error("expected full.model in working directory");
        rows.resize(n); gates.resize(ng); uses.resize(n);
        string line; getline(f,line);
        for(int p=0;p<dim;p++){
            getline(f,line); istringstream in(line);
            for(int x;in>>x;) rows[x][p/64]|=uint64_t(1)<<(p%64);
        }
        for(auto& g:gates) for(int& x:g) f>>x;
        for(int g=0;g<ng;g++) for(int t:{0,1}) uses[gates[g][t]].push_back(g);
        candidates.resize(nc); for(int& x:candidates) f>>x;
        for(int i;f>>i;) orig.push_back(i);
    }
} m;
struct State {
    vector<Row> rows=m.rows;
    array<Row,64*words> basis{};
    vector<int> lead, link;
    array<int,64*words> head;
    vector<int> pending;
    int rank=0;
    State():lead(m.n),link(m.n,-1){
        head.fill(-1);
        for(int i=0;i<m.n;i++) watch(i);
        close();
    }
    void watch(int i){
        auto& r=rows[i];
        int p;
        while((p=leading(r))>=0 && basis[p][p/64]){
            for(int j=0;j<=p/64;j++) r[j]^=basis[p][j];
        }
        lead[i]=p;
        if(p>=0){link[i]=head[p];head[p]=i;}
        else for(int g:m.uses[i]){
            const auto& a=m.gates[g];
            if(leading(rows[a[0]])<0 && leading(rows[a[1]])<0) pending.push_back(a[3]);
        }
    }
    void close(){
        while(!pending.empty()){
            int i=pending.back();pending.pop_back();
            int p=lead[i]; if(p<0) continue;
            basis[p]=rows[i];rank++;
            int n=head[p];head[p]=-1;
            while(n>=0){int next=link[n];watch(n);n=next;}
        }
    }
    void add(int i){pending.push_back(i);close();}
    double survival() const{
        // Rank-two projections of the AND graph have one forbidden point,
        // except the input projection, which has all four points.
        double logp=0;
        for(auto& g:m.gates){
            int known=0;for(int i:g) known+=lead[i]<0;
            if(known==7) logp-=1;
            else if(known==3) logp+=log2(.75);
        }
        // An imposed independent gate output already paid for its constraint.
        return logp;
    }
};
vector<int> readset(string path){
    ifstream f(path); if(!f) return m.orig;
    vector<int> s;for(int i; f>>i;) s.push_back(i);
    return s;
}
void save(string path,const vector<int>& s){
    ofstream f(path);for(int i:s) f<<i<<' '; f<<'\n';
}
int main(int argc,char**argv){
    string mode=argc>1?argv[1]:"width";
    int count=argc>2?stoi(argv[2]):10;
    mt19937 rng(argc>3?stoul(argv[3]):41);
    string dest=argc>4?argv[4]:"best.set";
    auto best=readset(dest),curr=best;
    State root;
    if(const char* value=getenv("LOW_OUTPUTS")){
        int bits=stoi(value);
        if(words!=4 || bits<0 || bits>3)throw runtime_error("two full output low bits required");
        for(int k=0;k<2;k++)root.add(m.gates[128*k+1][(bits>>k&1)?3:4]);
    }
    State initial=root;
    for(int v:best) initial.add(v);
    if(initial.rank!=m.dim) throw runtime_error("incomplete input");
    if(mode=="order"){
        // Backwards greedy, then optimize the sum of estimated live levels.
        vector<int> ordered, pool=best;
        while(!pool.empty()){
            double high=1e30;int idx=-1;
            for(int j=0;j<(int)pool.size();j++){
                State st=root;for(int i:pool) if(i!=pool[j]) st.add(i);
                double score=st.survival()+st.rank-(pool.size()-1);
                if(score<high){high=score;idx=j;}
            }
            ordered.push_back(pool[idx]);pool.erase(pool.begin()+idx);
        }
        reverse(ordered.begin(),ordered.end());
        save(dest+".order",ordered);
        return 0;
    }
    auto candidates=m.candidates;
    for(auto& g:m.gates) candidates.insert(candidates.end(),g.begin(),g.begin()+3);
    sort(candidates.begin(),candidates.end());candidates.erase(unique(candidates.begin(),candidates.end()),candidates.end());
    if(mode=="tabu"){
        auto objective=[&](const State& st){
            int partial=0;
            for(auto g:m.gates){
                if(st.lead[g[0]]<0 && st.lead[g[1]]<0)continue;
                for(int j=0;j<3;j++)partial+=st.lead[g[j]]<0;
            }
            return 4*st.rank+partial;
        };
        vector<int> top;int high=-1;
        for(int it=0;it<count;it++){
            if(it%400==0 || curr.size()==best.size()){
                if(it%800==400 && !top.empty())curr=top;
                else{curr=best;shuffle(curr.begin(),curr.end(),rng);curr.pop_back();}
            }
            int remove=rng()%curr.size();
            int gone=curr[remove];curr.erase(curr.begin()+remove);
            State st=root;for(int v:curr)st.add(v);
            vector<int> opts=candidates;
            shuffle(opts.begin(),opts.end(),rng);
            opts.resize(min(180,int(opts.size())));
            for(auto g:m.gates){
                int known=(st.lead[g[0]]<0)+(st.lead[g[1]]<0)+(st.lead[g[2]]<0);
                if(known==1)for(int j=0;j<3;j++)if(st.lead[g[j]]>=0)opts.push_back(g[j]);
            }
            opts.push_back(gone);
            int chosen=gone,hi=-100000,clean=0;
            int temp=2+int(22*(1.-(it%400)/400.));
            for(int v:opts){
                if(st.lead[v]<0)continue;
                State ch=st;ch.add(v);
                if(ch.rank==m.dim){
                    curr.push_back(v);best=curr;save(dest,best);
                    cout<<"iteration "<<it<<" width "<<best.size()<<endl;
                    top.clear();high=-1;break;
                }
                int score=objective(ch);
                int random=int(rng()%(temp*2))-(v==gone?temp:0);
                if(score+random>hi){hi=score+random;clean=score;chosen=v;}
            }
            if(curr.size()==best.size())continue;
            curr.push_back(chosen);
            if(clean>high){high=clean;top=curr;}
        }
        cout<<"completed width "<<best.size()<<endl;return 0;
    }
    if(mode=="repair"){
        for(int it=0;it<count;it++){
            if(it%500==0)curr=best;
            shuffle(curr.begin(),curr.end(),rng);
            int cut=2+rng()%7;
            vector<int> next(curr.begin()+cut,curr.end());
            State st=root;
            for(int v:next)st.add(v);
            int limit=min((int)best.size()+3,(int)curr.size()+1);
            while(st.rank<m.dim && (int)next.size()<limit){
                vector<pair<int,int>> opts;
                vector<int> active(curr.begin(),curr.begin()+cut);
                for(auto& g:m.gates){
                    if(st.lead[g[0]]<0 && st.lead[g[1]]<0)continue;
                    if(st.lead[g[0]]<0 || st.lead[g[1]]<0 || st.lead[g[2]]<0){
                        for(int j=0;j<3;j++) if(st.lead[g[j]]>=0)active.push_back(g[j]);
                    }
                }
                for(int j=0;j<30;j++)active.push_back(candidates[rng()%candidates.size()]);
                sort(active.begin(),active.end());active.erase(unique(active.begin(),active.end()),active.end());
                for(int v:active){
                    if(st.lead[v]<0)continue;
                    State ch=st;ch.add(v);
                    int noise=rng()%70;
                    opts.emplace_back(20*ch.rank+noise,v);
                }
                if(opts.empty())break;
                int v=max_element(opts.begin(),opts.end())->second;
                next.push_back(v);st.add(v);
            }
            if(st.rank!=m.dim)continue;
            if(next.size()<best.size()){
                best=next;save(dest,best);
                cout<<"iteration "<<it<<" width "<<best.size()<<endl;
            }
            if(next.size()<=curr.size() || rng()%15==0)curr=next;
        }
        save(dest,best);cout<<"repaired width "<<best.size()<<endl;return 0;
    }
    if(mode=="tree"){
        auto cost=[&](const vector<int>& trial,vector<int>& reduced){
            auto st=root;double n=1;
            reduced.clear();
            for(int v:trial){
                if(st.lead[v]<0) continue;
                n+=std::exp2(1.+st.rank+st.survival());
                st.add(v);reduced.push_back(v);
                if(st.rank==m.dim) break;
            }
            return st.rank==m.dim ? std::log2(n) : 300.;
        };
        vector<int> next,trim;
        double opt=cost(best,trim),score=opt;best=curr=trim;
        uniform_real_distribution<double> prob(0,1);
        for(int i=0;i<count;i++){
            if(i%3000==0){curr=best;score=opt;}
            next=curr;
            int a=rng()%next.size(),b=rng()%next.size(),mode=rng()%10;
            if(mode<5){
                // Try any circuit coordinate; disproportional sampling around
                // the expensive late levels gives early ranks time to propagate.
                int v=candidates[rng()%candidates.size()];
                next.insert(next.begin()+a,v);
            }else if(mode==5){next.erase(next.begin()+a);}
            else if(mode<9){int v=next[a];next.erase(next.begin()+a);next.insert(next.begin()+b,v);}
            else{swap(next[a],next[b]);}
            auto fresh=cost(next,trim);
            double temp=(0.01+0.12*(1.-(i%3000)/3000.));
            if(fresh<opt-0.000001){
                auto previous=opt;best=trim;opt=fresh;save(dest+".tree",best);
                if(int(previous*4)!=int(fresh*4))cout<<"iteration "<<i<<" proxy "<<opt<<" width "<<best.size()<<endl;
            }
            if(fresh<=score || prob(rng)<std::exp((score-fresh)/temp)){
                score=fresh;curr=trim;
            }
        }
        save(dest+".tree",best);cout<<"final proxy "<<opt<<" width "<<best.size()<<endl;
        return 0;
    }
    for(int iteration=0;iteration<count;iteration++){
        if(iteration%751==0) curr=best;
        shuffle(curr.begin(),curr.end(),rng);
        int cut=2+(iteration%11==10); vector<int> rest(curr.begin()+cut,curr.end());
        State st=root;for(int v:rest) st.add(v);
        shuffle(candidates.begin(),candidates.end(),rng);
        int found=-1;
        for(int v:candidates){
            if(st.lead[v]<0) continue;
            State child=st;child.add(v);
            if(child.rank==m.dim){found=v;break;}
        }
        if(found>=0 || st.rank==m.dim){
            if(st.rank!=m.dim) rest.push_back(found);
            curr=rest;
            if(curr.size()<best.size()){
                best=curr;save(dest,best);
                cout<<"iteration "<<iteration<<" width "<<best.size()<<endl;
            }
        }else{
            // Exchange one coordinate while preserving completeness.
            rest.push_back(curr[0]);st.add(curr[0]);
            if(cut==3){rest.push_back(curr[1]);st.add(curr[1]);}
            for(int v:candidates){
                if(st.lead[v]<0) continue;
                State child=st;child.add(v);
                if(child.rank==m.dim){rest.push_back(v);curr=rest;break;}
            }
        }
    }
    save(dest,best);
    cout<<"complete width "<<best.size()<<endl;
    return 0;
}
