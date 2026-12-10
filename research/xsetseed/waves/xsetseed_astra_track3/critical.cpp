#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <vector>
#include <omp.h>
using namespace std;
using W=uint32_t;using U=uint64_t;
U salt(U x){x+=0x9e3779b97f4a7c15;x=(x^(x>>30))*0xbf58476d1ce4e5b9;return (x^(x>>27))*0x94d049bb133111eb^( ( (x^(x>>27))*0x94d049bb133111eb )>>31);}
struct Group{U hash;int head,count;W vars;};
int main(int argc,char**argv){
    if(argc!=3)return 2;
    int r=atoi(argv[1]),limit=atoi(argv[2]),n,L;
    if(!(cin>>n>>L)||r>=n||n>24||L<1)return 2;
    vector<W>x(L); for(W&v:x)cin>>v;
    W N=W{1}<<n,all=N-1;int H=1<<(n-r),D=1<<r;
    int tb=bit_ceil(unsigned(2*min(H,L)));vector<U> salts(D);for(int j=0;j<D;j++)salts[j]=salt(j);
    vector<W>sets;
    for(W s=(1u<<r)-1;s<N;){sets.push_back(s);W a=s&-s,b=s+a;s=b|(((s^b)>>2)/a);if(limit&&int(sets.size())>=limit)break;}
    int Bmin=L+1,Zmin=L+1,bi=0,zi=0;W bs=0,zs=0;
    #pragma omp parallel
    {
        vector<Group> g(H);
        vector<int> tag(H,-1),live,slot(tb),slotTag(tb,-1),next(L);
        vector<W> col(L);
        #pragma omp for schedule(dynamic,32)
        for(int it=0;it<int(sets.size());it++){
            W S=sets[it],T=all^S;live.clear();
            for(int k=0;k<L;k++){
                int i=_pext_u32(x[k],T);W j=_pext_u32(x[k],S);
                if(tag[i]!=it){tag[i]=it;live.push_back(i);g[i]={0,-1,0,0};}
                auto& h=g[i];h.hash^=salts[j];h.vars|=j;h.count++;next[k]=h.head;h.head=k;col[k]=j;
            }
            auto member=[&](int h,W target){
                for(int p=g[h].head;p!=-1;p=next[p])if(col[p]==target)return true;
                return false;
            };
            int uniq=0;array<int,24>ind{}, zcount{};
            for(int h:live){
                auto row=g[h];int idx=row.hash&(tb-1);
                bool duplicate=false;
                while(slotTag[idx]==it){
                    int other=slot[idx];
                    if(g[other].hash==row.hash && g[other].count==row.count){
                        bool same=true;
                        for(int k=row.head;k!=-1 && same;k=next[k])same=member(other,col[k]);
                        if(same){duplicate=true;break;}
                    }
                    idx=(idx+1)&(tb-1);
                }
                if(duplicate)continue;
                slotTag[idx]=it;slot[idx]=h;uniq++;
                for(W z=row.vars;z;z&=z-1)zcount[countr_zero(z)]++;
                if(row.count%2==0){
                    W j0=col[row.head];
                    for(int k=next[row.head];k!=-1;k=next[k]){
                        W bit=col[k]^j0;
                        if(!has_single_bit(bit))continue;
                        bool free=true;
                        for(int p=row.head;p!=-1 && free;p=next[p])free=member(h,col[p]^bit);
                        if(free)ind[countr_zero(bit)]++;
                    }
                }
            }
            int jB=max_element(ind.begin(),ind.begin()+r)-ind.begin();
            int jZ=min_element(zcount.begin(),zcount.begin()+r)-zcount.begin();
            #pragma omp critical
            {
                if(uniq-ind[jB]<Bmin){Bmin=uniq-ind[jB];bs=S;bi=countr_zero(_pdep_u32(1u<<jB,S));}
                if(zcount[jZ]<Zmin){Zmin=zcount[jZ];zs=S;zi=countr_zero(_pdep_u32(1u<<jZ,S));}
            }
        }
    }
    cout<<"{\"n\":"<<n<<",\"models\":"<<L<<",\"r\":"<<r<<",\"subsets\":"<<sets.size()<<",\"B\":["<<Bmin<<","<<bs<<","<<bi<<"],\"Z\":["<<Zmin<<","<<zs<<","<<zi<<"]}\n";
}

