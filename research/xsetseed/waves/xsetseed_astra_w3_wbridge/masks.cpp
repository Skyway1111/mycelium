#include "mix.hpp"
#include <immintrin.h>
int main(int argc,char**argv){
    if(argc!=2)return 2;
    Mix f(std::stoi(argv[1]));U l,h;
    while(std::cin>>l>>h){
        bool reverse=std::popcount(l)<std::popcount(h);
        U anchor=reverse?h:l,observed=reverse?l:h,step=reverse?-G:G;
        int s=std::popcount(observed),free=f.n-std::popcount(anchor);
        std::vector<U> digits(U(1)<<free),seen(((U(1)<<s)+63)/64);
        for(U i=0;i<digits.size();i++)digits[i]=_pdep_u64(i,f.m^anchor);
        U count=0;
        for(U i=0;i<(U(1)<<std::popcount(anchor));i++){
            std::fill(seen.begin(),seen.end(),0);U x=_pdep_u64(i,anchor);
            for(U j:digits){
                U y=f.w(f.unw(x|j)+step),z=_pext_u64(y,observed);
                seen[z>>6]|=U(1)<<(z&63);
            }
            for(U block:seen)count+=std::popcount(block);
        }
        std::cout<<f.n<<','<<std::hex<<l<<','<<h<<std::dec<<','<<count<<std::endl;
    }
}
