#include "mix.hpp"
#include <immintrin.h>
int main(int argc,char**argv){
    if(argc<7||argc>8)return 2;bool mixed=argc==8&&std::string(argv[7])=="mixed";
    std::vector<int> rows;if(argc==8&&!mixed){for(char c:std::string(argv[7]))rows.push_back(std::stoi(std::string(1,c),nullptr,16));}
    int extra=mixed+int(rows.size());
    int n=std::stoi(argv[1]),l=std::stoi(argv[2]),h=std::stoi(argv[3]);Mix f(n);
    U free=std::stoull(argv[4],nullptr,16),base=std::stoull(argv[5],nullptr,16)&~free;
    std::ofstream out(argv[6],std::ios::binary);
    std::vector<U> bitmap,words;
    if(l+h+extra<=32)bitmap.resize(((U(1)<<(l+h+extra))+63)/64);
    for(U i=0;i<(U(1)<<std::popcount(free));i++){
        U u=base|_pdep_u64(i,free);
        // Compute the observable explicitly as XORs of physical w coordinates.
        U a=undo(f.w(u),f.b),b=undo(f.w(u+G),f.b);
        U z=(a&mask(l))|((b&mask(h))<<l);
        if(mixed)z|=(((a>>l)^(b>>h))&1)<<(l+h);
        U tails=(a>>l&3)|((b>>h&3)<<2);
        for(int j=0;j<int(rows.size());j++)z|=U(std::popcount(tails&rows[j])%2)<<(l+h+j);
        if(bitmap.empty())words.push_back(z);else bitmap[z>>6]|=U(1)<<(z&63);
    }
    U count=0;
    if(bitmap.empty()){
        std::sort(words.begin(),words.end());words.erase(std::unique(words.begin(),words.end()),words.end());
        count=words.size();out.write((char*)words.data(),8*words.size());
    }else{for(U v:bitmap)count+=std::popcount(v);out.write((char*)bitmap.data(),8*bitmap.size());}
    std::cout<<count<<'\n';
}
