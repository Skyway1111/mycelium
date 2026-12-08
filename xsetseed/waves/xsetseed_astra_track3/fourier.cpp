#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>
using namespace std;
using U=uint64_t;
static U mix(U x){x=(x^(x>>30))*0xBF58476D1CE4E5B9; return (x^(x>>27))*0x94D049BB133111EB;}
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    int k=atoi(argv[1]);
    if(k<1||k>30) return 2;
    U N=U{1}<<k,a,b,base=0x3ca692d380000000;
    if(!(cin>>hex>>a>>b)) return 2;
    vector<int32_t> f(N);
    for(U i=0;i<N;i++){
        U u=base+i;
        f[i]=1-2*(popcount((mix(u)&a)^(mix(u+0x9E3779B97F4A7C15)&b))&1);
    }
    for(U h=1;h<N;h*=2)
        for(U i=0;i<N;i+=2*h)
            for(U j=0;j<h;j++){
                int x=f[i+j],y=f[i+j+h]; f[i+j]=x+y;f[i+j+h]=x-y;
            }
    vector<U> energy(k+1);
    for(U i=0;i<N;i++) energy[popcount(i)]+=int64_t(f[i])*f[i];
    U sum=0;for(U x:energy) sum+=x;
    if(sum!=N*N) return 3;
    cout<<"{\"k\":"<<k<<",\"base\":"<<base<<",\"level_squared_sums\":[";
    for(int j=0;j<=k;j++)cout<<(j?",":"")<<energy[j];
    cout<<"]}\n";
}

