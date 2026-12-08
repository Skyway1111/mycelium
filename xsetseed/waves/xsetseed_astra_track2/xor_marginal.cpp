#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>
using U=uint64_t;
constexpr U G=0x9E3779B97F4A7C15ULL,K=0xBF58476D1CE4E5B9ULL;
int main(int argc,char**argv){
    int n=std::stoi(argv[1]), k=std::stoi(argv[2]),a=(30*n+32)/64;
    assert(k<=a && a+k<=n && k>=1 && k<=16);
    int N=1<<k,m=N-1;
    U gap=U(1)<<(a-k),high=U(1)<<(n-a-k);
    int gl=G&m,gm=(G>>a)&m;
    std::vector<U> count(N);
    std::vector<unsigned> mul(N);
    for(int i=0;i<N;i++)mul[i]=(i*K)&m;
    for(int l=0;l<N;l++){
        int q=(l+gl)&m;
        U ones=((G>>k)&(gap-1))+((l+gl)>>k);
        for(int v=0;v<N;v++){
            unsigned y=mul[l^v];
            count[y^mul[q^((v+gm)&m)]]+=gap-ones;
            count[y^mul[q^((v+gm+1)&m)]]+=ones;
        }
    }
    unsigned __int128 mass=0;int support=0;long double entropy=0;U peak=0;
    for(auto& f:count){
        f*=high;mass+=f;if(!f)continue;
        support++;peak=std::max(peak,f);
        long double p=std::ldexp((long double)f,-n);
        entropy-=p*std::log2(p);
    }
    assert(mass==((unsigned __int128)1<<n));
    if(argc>3){std::ofstream out(argv[3],std::ios::binary);out.write((char*)count.data(),8*N);}
    std::cout.precision(15);
    std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"support\":"<<support<<",\"entropy\":"<<entropy<<",\"max_count\":"<<peak<<"}\n";
}
