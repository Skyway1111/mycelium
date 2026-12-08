#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
using U=uint64_t;
struct Row{U l,h;int b;};
struct Cut{
    bool positive=false;int n,f,a,b;U mask,ops=0,blocked=0,open=0;
    static constexpr U G=0x9e3779b97f4a7c15ULL;
    std::vector<Row> rows;
    U mix(U u) const{
        U y=((u^(u>>a))*0xbf58476d1ce4e5b9ULL)&mask;
        return ((y^(y>>b))*0x94d049bb133111ebULL)&mask;
    }
    bool matches(U u) const{
        U l=mix(u),h=mix((u+G)&mask);
        for(const auto& r:rows)if((std::popcount((l&r.l)^(h&r.h))&1)!=r.b)return false;
        return true;
    }
    void emit(U fixed,U val){
        uint32_t record[]={uint32_t(fixed),uint32_t(val)};
        if(fwrite(record,sizeof(record),1,stdout)!=1)std::exit(3);
    }
    void leaf(U fixed,U val){
        U free=mask^fixed,t=0;
        do{
            ++ops;if(matches(val|t)){open++;if(positive)emit(fixed,val);return;}
            t=(t-free)&free;
        }while(t);
        if(!positive)emit(fixed,val);
        blocked++;
    }
    void walk(int j,int cg,int need,U fixed,U val){
        if(!need){leaf(fixed,val);return;}
        while(j<n-1 && int(G>>j&1)==cg)j++;
        // On a genuine carry choice, the next carry is exactly the input bit.
        if(j<n-1){
            U bit=U(1)<<j;
            walk(j+1,0,need-1,fixed|bit,val);walk(j+1,1,need-1,fixed|bit,val|bit);
        }else{
            U free=mask^fixed,bit=free&-free;
            walk(n,0,need-1,fixed|bit,val);walk(n,0,need-1,fixed|bit,val|bit);
        }
    }
    void run(){
        if(scanf("%d%d",&n,&f)!=2 || n>30 || f>n)std::exit(2);
        mask=(U(1)<<n)-1;a=(30*n+32)/64;b=(27*n+32)/64;
        for(int i=0;i<n;i++){Row r;if(scanf("%lu%lu%d",&r.l,&r.h,&r.b)!=3)std::exit(2);rows.push_back(r);}
        auto start=std::chrono::steady_clock::now();
        walk(0,0,n-f,0,0);
        fprintf(stderr,"{\"cut_free\":%d,\"word_evaluations\":%lu,\"cut_blocked\":%lu,\"cut_open\":%lu,\"cut_seconds\":%.8f}\n",f,ops,blocked,open,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    }
};
int main(int argc,char**){Cut c;c.positive=argc>1;c.run();}
