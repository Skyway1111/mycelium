#include "common.hpp"
#include <immintrin.h>
struct Rec{U key;I delta,death;};
struct Group{
    int m,n,classes=0;std::vector<U> last;
    std::vector<int64_t> distinct,visit,ok;
    Group(int m,int n):m(m),n(n),last(size_t(1)<<m,~U(0)),distinct(n+2),visit(n+2),ok(n+2){}
    void add(const Rec& r){
        U &lastkey=last[r.delta&mask(m)];
        int first=0;
        if(lastkey==~U(0))classes++;
        else first=1+std::countl_zero(lastkey^r.key)/2;
        lastkey=r.key;
        assert(first<=n);distinct[first]++;
        if(first<=int(r.death)){visit[first]++;visit[std::min(n+1,int(r.death)+1)]--;}
        if(first<int(r.death)){ok[first]++;ok[std::min(n+1,int(r.death))]--;}
    }
};
int main(int argc,char**argv){
    assert(argc==3);int n=std::stoi(argv[1]);assert(n<=28);Mix f(n);Matrix B(f,argv[2]);size_t size=U(1)<<n;
    std::vector<Rec> records(size);
    std::array<std::array<int,256>,4> earliest;
    for(int j=0;j<4;j++)for(int a=0;a<256;a++){
        int q=n+1;for(int i=0;i<n;i++){
            int p=B.piv[i];if((p/8==j) && ((a>>(p%8))&1))q=std::min(q,1+std::max(i,p));
        }
        earliest[j][a]=q;
    }
    for(size_t u=0;u<size;u++){
        U l=f.x(u),h=f.x(u+G),s=B.fail(l,h);I death=n+1;
        for(int j=0;j<(n+7)/8;j++)death=std::min(death,I(earliest[j][(s>>(8*j))&255]));
        U key=_pdep_u64(rev(l)>>32,0xaaaaaaaaaaaaaaaaull)|_pdep_u64(rev(h)>>32,0x5555555555555555ull);
        records[u]={key,I(f.middle(u+G)-f.middle(u)),death};
    }
    std::sort(records.begin(),records.end(),[](auto&a,auto&b){return a.key<b.key;});
    std::vector<Group> groups;for(int m:{0,8,12,16,20})if(m<=n)groups.emplace_back(m,n);
    for(auto &r:records)for(auto& g:groups)g.add(r);
    std::cout<<"m,classes,k,physical,visited,survive\n";
    for(auto& g:groups)for(int k=0;k<=n;k++){
        if(k){g.distinct[k]+=g.distinct[k-1];g.visit[k]+=g.visit[k-1];g.ok[k]+=g.ok[k-1];}
        std::cout<<g.m<<','<<g.classes<<','<<k<<','<<g.distinct[k]<<','<<g.visit[k]<<','<<g.ok[k]<<'\n';
    }
}

