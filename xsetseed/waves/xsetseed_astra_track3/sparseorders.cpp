#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <vector>
using namespace std;
using W=uint32_t;using U=uint64_t;
int main(){
    int n,L;if(!(cin>>n>>L)||n>24||L<1||L>64)return 2;
    vector<W>x(L);for(auto& v:x)cin>>v;
    W N=W{1}<<n,all=N-1;
    vector<array<uint8_t,4>> best(N);
    for(W S=1;S<N;S++){
        W T=all^S;
        U rows[64]{},used=0;W sv[64]{};
        for(int i=0;i<L;i++){
            int h=i,j=i;
            for(int a=0;a<i && (h==i || j==i);a++){
                W diff=x[a]^x[i];
                if(h==i && !(diff&T))h=a;
                if(j==i && !(diff&S))j=a;
            }
            rows[h]|=U{1}<<j;sv[j]=x[j]&S;
        }
        U distinct[64]{},basis[64]{};int dr=0,r2=0;
        for(int i=0;i<L;i++) if(rows[i]){
            U v=rows[i];used|=v;
            if(find(distinct,distinct+dr,v)==distinct+dr) distinct[dr++]=v;
            while(v){
                int b=countr_zero(v);
                if(!basis[b]){basis[b]=v;r2++;break;}
                v^=basis[b];
            }
        }
        int B[24]{},Z[24]{};
        for(int t=0;t<dr;t++){
            U row=distinct[t],rb=row;W has=0,ind=0,first=sv[countr_zero(rb)];
            for(U v=rb;v;v&=v-1){
                W a=sv[countr_zero(v)];has|=a;
                W diff=a^first;if(has_single_bit(diff))ind|=diff;
            }
            for(W mask=ind;mask;mask&=mask-1){
                W bit=mask&-mask;
                for(U v=rb;v;v&=v-1){
                    W want=sv[countr_zero(v)]^bit;bool found=false;
                    for(U w=rb;w;w&=w-1) if(sv[countr_zero(w)]==want){found=true;break;}
                    if(!found){ind^=bit;break;}
                }
            }
            for(W k=ind;k;k&=k-1)B[countr_zero(k)]++;
            for(W k=has;k;k&=k-1)Z[countr_zero(k)]++;
        }
        int cap=min(dr,popcount(used));
        array<int,4> v={100,100,100,100};
        for(W k=S;k;k&=k-1){
            int b=countr_zero(k);
            auto child=best[S^(W{1}<<b)];
            array<int,4> edge={dr-B[b],Z[b],r2,cap};
            for(int i=0;i<4;i++)v[i]=min(v[i],max(int(child[i]),edge[i]));
        }
        for(int i=0;i<4;i++)best[S][i]=v[i];
    }
    auto v=best.back();
    cout<<"{\"n\":"<<n<<",\"solutions\":"<<L<<",\"optimum_ROBDD\":"<<int(v[0])<<",\"optimum_ZDD\":"<<int(v[1])
        <<",\"TT_Q_lower\":"<<int(v[2])<<",\"TT_Q_upper\":"<<int(v[3])<<"}\n";
}

