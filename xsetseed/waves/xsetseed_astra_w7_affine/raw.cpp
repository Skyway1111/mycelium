#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>
using U = uint64_t;
U mask(int n) { return n==64 ? ~U(0) : (U(1)<<n)-1; }
U witness_stride(int n,int a) {
    int period[]{0,1,3,2};
    U g=(U(1)<<(n-1))|1;
    for(int i=0;i<a;i++) {
        int d=period[i%4];
        g |= U(d>>1)<<i;
        g |= U(d&1)<<(a+i);
    }
    return g;
}
int main(int argc,char**argv) {
    if(argc!=2)return 2;
    int n=std::atoi(argv[1]);
    if((n<12 || n>24) && n!=64)return 2;
    int a=(30*n+32)/64, b=(27*n+32)/64;
    U g=witness_stride(n,a), k=(U(1)<<(n-1))|1;
    U limit=U(1)<<(n==64?16:n);
    for(int cut=0;cut<2;cut++){
        int q=cut?(10*n+32)/64:(n-a)/2, p=cut?(40*n+32)/64:n-q;
        for(int rev=0;rev<2;rev++){
            std::vector<uint8_t> seen;
            std::vector<U> section;
            if(n<64)seen.resize(U(1)<<(p+q));
            U count=0;
            for(U i=0;i<limit;i++) {
                U u=n==64?(0x61b984c9b31eec45ULL^i^(i<<27)^(i<<47)):i;
                U next=(u+(rev?-g:g))&mask(n);
                auto branch=[&](U raw,int s){
                    U y=((raw^(raw>>a))*k)&mask(n);
                    U fixed=y&mask(s),high=y^fixed;
                    U w=y^(y>>b),base=fixed^(fixed>>b);
                    if(w!=(base^high^(high>>b)))std::abort();
                    if(s>b && ((w^base)&mask(s-b)))std::abort();
                    return fixed;
                };
                U key=(branch(u,p)<<q)|branch(next,q);
                if(n==64)section.push_back(key);
                else if(!seen[key]){seen[key]=1;count++;}
            }
            if(n==64){
                std::sort(section.begin(),section.end());
                count=std::unique(section.begin(),section.end())-section.begin();
            }
            std::cout<<n<<','<<p<<','<<q<<','<<rev<<','<<g<<','<<limit<<','<<count<<'\n';
        }
    }
}
