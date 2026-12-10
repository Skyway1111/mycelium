// Prove an entire fixed guess set sufficient by splitting only on already-known parities.
#define main search_cli
#include "search.cpp"
#undef main
#include <memory>
struct Cert {
    int selector=-1,zero=-1,one=-1;
    std::unique_ptr<Cert> child[2];
};
struct Option{int s,z,o,low,high;};
int budget;
unique_ptr<Cert> prove(const State& st,int depth){
    if(st.rank==m.dim)return make_unique<Cert>();
    if(depth==0 || --budget<0)return {};
    vector<Option> opts;
    for(auto g:m.gates){
        for(int j=0;j<3;j++){
            int s=g[j];
            if(st.lead[s]>=0)continue;
            // For u XOR v = 0, w=u, otherwise w=0.
            int z=j==2?g[4]:g[3],o=j==2?g[3]:(j==0?g[5]:g[4]);
            if(st.lead[z]<0 || st.lead[o]<0)continue;
            State a=st,b=st;a.add(z);b.add(o);
            opts.push_back({s,z,o,min(a.rank,b.rank),max(a.rank,b.rank)});
        }
    }
    sort(opts.begin(),opts.end(),[](auto a,auto b){return tie(a.low,a.high)>tie(b.low,b.high);});
    for(auto op:opts){
        if(budget<0)break;
        State a=st,b=st;a.add(op.z);b.add(op.o);
        auto x=prove(a,depth-1);if(!x)continue;
        auto y=prove(b,depth-1);if(!y)continue;
        auto ans=make_unique<Cert>();ans->selector=op.s;ans->zero=op.z;ans->one=op.o;
        ans->child[0]=std::move(x);ans->child[1]=std::move(y);return ans;
    }
    return {};
}
void write_cert(ostream& f,const Cert& c){
    f<<c.selector<<" "<<c.zero<<" "<<c.one<<"\n";
    if(c.selector>=0){write_cert(f,*c.child[0]);write_cert(f,*c.child[1]);}
}
int main(int argc,char**argv){
    if(argc!=5)return 1;
    auto current=readset(argv[1]);mt19937 rng(stoul(argv[2]));
    int cap=stoi(argv[3]),depth=stoi(argv[4]);
    while(true){
        vector<int> perm=current;shuffle(perm.begin(),perm.end(),rng);bool changed=false;
        for(int v:perm){
            State st;vector<int> rest;
            for(int w:current)if(w!=v){st.add(w);rest.push_back(w);}
            budget=cap;auto cert=prove(st,depth);
            if(!cert)continue;
            current=rest;changed=true;
            string dest=string(argv[1])+".cert";
            save(dest+".set",current);ofstream f(dest);write_cert(f,*cert);
            cout<<"width "<<current.size()<<" remaining budget "<<budget<<endl;break;
        }
        if(!changed)break;
    }
}
