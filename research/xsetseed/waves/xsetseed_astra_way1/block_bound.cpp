#include <array>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
using V=std::array<uint64_t,16>;
int go[4][16][4]={};
uint64_t hi[16]={},which[16]={};
void expand(int level,int max,const V &v,uint64_t ds){
    auto total=std::accumulate(v.begin(),v.end(),uint64_t(0));
    if(total>hi[level]){hi[level]=total;which[level]=ds;}
    if(level==max)return;
    for(int d=0;d<4;d++){
        V z={};
        for(int i=1;i<16;i++)if(v[i])for(int j=0;j<4;j++)
            if(int m=go[d][i][j])z[m]+=v[i];
        expand(level+1,max,z,ds*4+d);
    }
}
int main(int argc,char**argv){
    int max=std::atoi(argv[1]);
    for(int d=0;d<4;d++)for(int i=1;i<16;i++)for(int c=0;c<4;c++)if(i>>c&1){
        for(int a=0;a<2;a++)for(int b=0;b<2;b++){
            int l=a+(d&1)+(c&1),h=b+(d>>1)+(c>>1);
            go[d][i][(a^b)+2*((l^h)&1)]|=1<<((l>>1)+2*(h>>1));
        }
    }
    V start={};start[15]=1;expand(0,max,start,0);
    for(int i=1;i<=max;i++)printf("{\"b\":%d,\"max_words\":%lu,\"witness_base4\":%lu}\n",i,hi[i],which[i]);
}

