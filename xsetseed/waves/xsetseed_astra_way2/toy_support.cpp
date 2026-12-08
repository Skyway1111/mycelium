// Exhaust all support flats that can improve a binary generalized weight at small width.
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
using U=uint64_t;
int n;
U col[64]{},piv[32]{},win[32]{};
int best[32]{};
void dfs(int j,int r,int used,U chosen){
    if(used>best[r]){best[r]=used;win[r]=chosen;}
    int available=used+2*n-j;
    bool improve=false;for(int rr=r;rr<n;rr++)if(available>best[rr]){improve=true;break;}
    if(j==2*n||!improve)return;
    if(r==n-1){
        for(;j<2*n;j++){
            U z=col[j];while(z){int b=std::countr_zero(z);if(!piv[b])break;z^=piv[b];}
            if(!z){used++;chosen|=U(1)<<j;}
        }
        if(used>best[r]){best[r]=used;win[r]=chosen;}return;
    }
    U z=col[j];while(z){int b=std::countr_zero(z);if(!piv[b])break;z^=piv[b];}
    if(!z){dfs(j+1,r,used+1,chosen|(U(1)<<j));return;}
    int b=std::countr_zero(z);piv[b]=z;dfs(j+1,r+1,used+1,chosen|(U(1)<<j));piv[b]=0;
    dfs(j+1,r,used,chosen);
}
int main(int argc,char**argv){
    if(argc!=2)return 2;n=std::stoi(argv[1]);if(n>16)return 2;
    std::ifstream in("matrix"+std::to_string(n)+".txt");
    for(int i=0;i<n;i++){U v;in>>std::hex>>v;col[i]=U(1)<<i;for(int j=0;j<n;j++)col[n+j]|=((v>>j)&1)<<i;}
    dfs(0,0,0,0);
    for(int k=1;k<=n;k++)std::cout<<k<<" "<<2*n-best[n-k]<<" "<<std::hex<<((U(1)<<(2*n))-1 ^win[n-k])<<std::dec<<"\n";
}
