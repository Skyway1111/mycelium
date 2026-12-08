#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
using U=uint32_t;
constexpr U K=0x133111eb;
struct Hull{
    U base=0,piv[32]={},used=0;
    U reduce(U x) const {while(x){int i=31-std::countl_zero(x);if(!piv[i])break;x^=piv[i];}return x;}
    void add(U x){if((x=reduce(x))){int i=31-std::countl_zero(x);piv[i]=x;used|=U(1)<<i;}}
};
struct Run{
    int n,s,mode;
    U d,t,mask,inv=1,mat[4][256]={};
    uint64_t hist[33][33]={},reject[33]={};
    U linear(U x){return mat[0][x&255]^mat[1][x>>8&255]^mat[2][x>>16&255]^mat[3][x>>24];}
    U f(U y){return K*(y^(y>>s))&mask;}
    U ai(U w){U z=w;for(int i=s;i<n;i+=s)z^=w>>i; return z;}
    U fi(U x){return ai(inv*x&mask);}
    U value(U x){
        if(mode>=6)return (fi(x)-fi(linear(x)^t))&mask;
        if(mode>=4)return f((fi(x)-d)&mask)^linear(x);
        U y=mode>=2?ai(x):x;
        return f(y)^linear(f((y+d)&mask));
    }
    void tree(int depth,U z,Hull& h){
        if(depth==n)h.base=value(z);
        else{
            tree(depth+1,z,h);
            Hull b;
            tree(depth+1,z|(U(1)<<((mode&1)?n-1-depth:depth)),b);
            if(h.used!=mask){
                h.add(h.base^b.base);
                for(U m=b.used;m;m&=m-1)h.add(b.piv[std::countr_zero(m)]);
            }
        }
        hist[depth][std::popcount(h.used)]++;
        reject[depth]+=h.reduce((mode>=6?d:t)^h.base)!=0;
    }
};
int main(){
    Run a={};if(scanf("%d%d%u%u",&a.n,&a.s,&a.d,&a.t)!=4)return 1;
    a.mask=(U(1)<<a.n)-1;for(int i=0;i<5;i++)a.inv*=2-K*a.inv;
    for(int i=0;i<a.n;i++){
        U row;if(scanf("%u",&row)!=1)return 1;
        for(int b=0;b<(a.n+7)/8;b++)
            for(int j=0;j<256;j++)a.mat[b][j]|=U(std::popcount(row&(U(j)<<(b*8)))&1)<<i;
    }
    for(int mode=0;mode<8;mode++){
        a.mode=mode;for(auto &row:a.hist)std::fill(row,row+33,0);
        std::fill(a.reject,a.reject+33,0);Hull h;a.tree(0,0,h);
        printf("{\"n\":%d,\"mode_index\":%d,\"depths\":[",a.n,mode);
        for(int p=0;p<=a.n;p++){
            printf("%s{\"outside\":%lu,\"rank_hist\":{",p?",":"",a.reject[p]);bool first=true;
            for(int r=0;r<=a.n;r++)if(a.hist[p][r]){
                printf("%s\"%d\":%lu",first?"":",",r,a.hist[p][r]);first=false;
            }
            printf("}}");
        }
        printf("]}\n");fflush(stdout);
    }
}
