#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
using U=uint32_t;
int main(){
    int n,s;U d,t;
    if(scanf("%d%d%u%u",&n,&s,&d,&t)!=4)return 1;
    U lut[4][256]={},mask=n==32?~U(0):(U(1)<<n)-1;
    for(int i=0;i<n;i++){
        U r;if(scanf("%u",&r)!=1)return 1;
        for(int b=0;b<(n+7)/8;b++)for(int a=0;a<256;a++)
            lut[b][a]|=U(std::popcount(r&(U(a)<<(8*b)))&1)<<i;
    }
    std::vector<U> answers;
    auto start=std::chrono::steady_clock::now();
    for(uint64_t i=0;i<(uint64_t(1)<<n);i++){
        U y=U(i),yh=(y+d)&mask;
        U l=0x133111ebU*(y^(y>>s))&mask,h=0x133111ebU*(yh^(yh>>s))&mask;
        U v=lut[0][h&255]^lut[1][h>>8&255]^lut[2][h>>16&255]^lut[3][h>>24];
        if((v^l)==t)answers.push_back(y);
    }
    auto secs=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    printf("{\"seconds\":%.9f,\"solutions\":[",secs);bool first=true;
    for(U y:answers){printf("%s%u",first?"":",",y);first=false;}printf("]}\n");
}
