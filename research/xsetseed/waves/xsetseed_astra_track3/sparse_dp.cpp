#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <omp.h>
#include <immintrin.h>
using namespace std;
using W=uint32_t;using U=uint64_t;
U salt(U x){x+=0x9e3779b97f4a7c15;x=(x^(x>>30))*0xbf58476d1ce4e5b9;x=(x^(x>>27))*0x94d049bb133111eb;return x^(x>>31);}
struct Group{U hash;int head,count;W vars;};
int main(int argc,char**argv){
    int n,L;if(argc!=3 || !(cin>>n>>L)||L>512||n>24)return 2;
    int floorB=atoi(argv[1]),floorZ=atoi(argv[2]);vector<W>x(L);for(W& v:x)cin>>v;
    W N=1u<<n,all=N-1;array<int,4> floor={floorB,floorZ,L,L};vector<array<uint16_t,4>> dp(N);
    int finalR=0;array<int,4> result{};
    for(int phase=-1;phase<=n;phase++){
        if(phase==0)continue;
        int r=phase<0?n/2:phase,H=1<<(n-r),D=1<<r;
        int bcap=(r<4?min(L,1<<(1<<r)):L);
        if(phase>0 && min(H,bcap)<=min(floorB,floorZ) && min({H,D,L})<=floor[2]){
            if(finalR>0 && H<=min({floorB,floorZ,floor[2]}))break;
            if(!finalR)continue;
        }
        vector<W> sets;
        for(W S=(1u<<r)-1;S<N;){sets.push_back(S);W a=S&-S,b=S+a;S=b|(((S^b)>>2)/a);}
        vector<U> salts(D);for(int i=0;i<D;i++)salts[i]=salt(i);
        int tb=bit_ceil(unsigned(2*min(H,L)));
        array<int,4> layer={L+1,L+1,L+1,L+1};
        #pragma omp parallel
        {
            vector<Group> g(L);
            vector<int> rt(H,-1),ridx(H),ct(D,-1),cidx(D),tag(tb,-1),slot(tb),nr(L),nc(L),cc(L),rr(L),rh(L),ch(L),rd(L),cd(L),queue(2*L+2);
            vector<W> col(L);vector<uint8_t> deadR(L),deadC(L);
            array<int,4> local={L+1,L+1,L+1,L+1};
            #pragma omp for schedule(dynamic,64)
            for(int it=0;it<int(sets.size());it++){
                W S=sets[it],T=all^S;int R=0,C=0;
                for(int k=0;k<L;k++){
                    int a=_pext_u32(x[k],T),b=_pext_u32(x[k],S);
                    if(rt[a]!=it){rt[a]=it;ridx[a]=R;g[R]={0,-1,0,0};rh[R]=-1;rd[R++]=0;}
                    if(ct[b]!=it){ct[b]=it;cidx[b]=C;ch[C]=-1;cd[C++]=0;}
                    int i=ridx[a],j=cidx[b];g[i].hash^=salts[b];g[i].vars|=b;g[i].count++;g[i].head=k;
                    rr[k]=i;cc[k]=j;nr[k]=rh[i];nc[k]=ch[j];rh[i]=ch[j]=k;rd[i]++;cd[j]++;col[k]=b;
                }
                int low=0,high=min(R,C);
                if(phase<0 || high>floor[2]){
                    // Each degree-one row/column supplies one unit pivot over every field.
                    fill(deadR.begin(),deadR.begin()+R,0);fill(deadC.begin(),deadC.begin()+C,0);
                    int end=0,br=R,bc=C;
                    for(int i=0;i<R;i++)if(rd[i]==1)queue[end++]=i;
                    for(int j=0;j<C;j++)if(cd[j]==1)queue[end++]=L+j;
                    for(int q=0;q<end;q++){
                        int i=queue[q],j=-1;
                        if(i<L){
                            if(deadR[i]||rd[i]!=1)continue;
                            for(int e=rh[i];e!=-1;e=nr[e])if(!deadC[cc[e]]){j=cc[e];break;}
                        }else{
                            j=i-L;if(deadC[j]||cd[j]!=1)continue;
                            for(int e=ch[j];e!=-1;e=nc[e])if(!deadR[rr[e]]){i=rr[e];break;}
                        }
                        if(j<0 || i>=R) abort();
                        deadR[i]=deadC[j]=1;br--;bc--;low++;
                        for(int e=rh[i];e!=-1;e=nr[e])if(!deadC[cc[e]] && --cd[cc[e]]==1)queue[end++]=L+cc[e];
                        for(int e=ch[j];e!=-1;e=nc[e])if(!deadR[rr[e]] && --rd[rr[e]]==1)queue[end++]=rr[e];
                    }
                    int er=0,ec=0;for(int i=0;i<R;i++)er+=!deadR[i]&&rd[i]>0;for(int j=0;j<C;j++)ec+=!deadC[j]&&cd[j]>0;
                    high=low+min(er,ec);
                }
                if(phase<0){local[2]=min(local[2],low);continue;}
                auto member=[&](int i,W v){for(int e=rh[i];e!=-1;e=nr[e])if(col[e]==v)return true;return false;};
                array<int,24> ind{},zc{};int uniq=0;
                if(min(R,bcap)>min(floorB,floorZ))for(int i=0;i<R;i++){
                    auto row=g[i];int idx=row.hash&(tb-1);bool dup=false;
                    while(tag[idx]==it){
                        int v=slot[idx];if(g[v].hash==row.hash && g[v].count==row.count){
                            bool same=true;for(int e=rh[i];e!=-1&&same;e=nr[e])same=member(v,col[e]);
                            if(same){dup=true;break;}
                        }
                        idx=(idx+1)&(tb-1);
                    }
                    if(dup)continue;tag[idx]=it;slot[idx]=i;uniq++;
                    for(W m=row.vars;m;m&=m-1)zc[countr_zero(m)]++;
                    if(!(row.count&1)){
                        W first=col[rh[i]];
                        for(int e=nr[rh[i]];e!=-1;e=nr[e]){
                            W bit=first^col[e];if(!has_single_bit(bit))continue;
                            bool free=true;for(int p=rh[i];p!=-1&&free;p=nr[p])free=member(i,col[p]^bit);
                            if(free)ind[countr_zero(bit)]++;
                        }
                    }
                }
                array<int,4> best={L+1,L+1,L+1,L+1};int j=0;
                for(W m=S;m;m&=m-1,j++){
                    auto child=dp[S^(m&-m)];
                    array<int,4> edge={uniq-ind[j],zc[j],low,high};
                    for(int t=0;t<4;t++)best[t]=min(best[t],max({int(child[t]),edge[t],floor[t]}));
                }
                for(int t=0;t<4;t++){dp[S][t]=best[t];local[t]=min(local[t],best[t]);}
            }
            #pragma omp critical
            for(int i=0;i<4;i++)layer[i]=min(layer[i],local[i]);
        }
        if(phase<0){floor[2]=floor[3]=layer[2];}
        else {finalR=r;result=layer;}
    }
    cout<<"{\"n\":"<<n<<",\"L\":"<<L<<",\"balanced_peel_lower\":"<<floor[2]<<",\"last_layer\":"<<finalR
        <<",\"ROBDD\":"<<result[0]<<",\"ZDD\":"<<result[1]<<",\"TT_lower\":"<<result[2]<<",\"TT_upper\":"<<result[3]<<"}\n";
}

