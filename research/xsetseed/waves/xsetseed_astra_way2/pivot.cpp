// Mixed rows x_L[j] xor x_H[j-1], solved in increasing order with one trial per free word.
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
using U=uint64_t;
constexpr U K1=0xbf58476d1ce4e5b9ULL,K2=0x94d049bb133111ebULL,G=0x9e3779b97f4a7c15ULL;
int main(int argc,char**argv){
    if(argc!=3)return 2;
    int n=std::atoi(argv[1]),freeActive=std::atoi(argv[2]),a=(30*n+32)/64,b=(27*n+32)/64,k=n-a-b-1;
    if(k<=0||freeActive>n-k||freeActive+k>=64)return 2;
    U m=n==64?~U(0):(U(1)<<n)-1,hmask=(U(1)<<k)-1,lowmask=(U(1)<<(n-k))-1;
    U base=0x928d13afa3547100ULL&lowmask&~((U(1)<<freeActive)-1);
    auto f=[&](U x){U y=((x^(x>>a))*K1)&m;return ((y^(y>>b))*K2)&m;};
    auto obs=[&](U u){return ((f(u)>>1)^f((u+G)&m))&hmask;};
    U t=obs(base+395),expected=0;
    for(int scan=0;scan<2;scan++){
        auto start=std::chrono::steady_clock::now();U sum=0,c=0,visits=0;
        for(U i=0;i<(U(1)<<freeActive);i++){
            U u=base+i;
            if(scan){for(U h=0;h<=hmask;h++){U z=u|(h<<(n-k));visits++;if(obs(z)==t){sum+=z;c++;}}}
            else {for(int j=0;j<k;j++)u|=(((obs(u)^t)>>j)&1)<<(n-k+j);
                visits++;sum+=u;c++;}
        }
        if(!scan)expected=sum;else if(expected!=sum||c!=(U(1)<<freeActive))return 4;
        std::cout<<n<<" "<<k<<" "<<freeActive<<" "<<(scan?"scan":"pivot")<<" "<<visits<<" "<<c<<" "<<sum<<" "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";
    }
}
