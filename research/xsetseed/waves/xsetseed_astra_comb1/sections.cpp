#include "common.hpp"
#include "slicecount.hpp"
#include "lanes.hpp"
#include <optional>
// Evaluate independent random 32-bit left prefixes. Retain a random coset of
// low-right targets. Its distinct fraction is unbiased for global coverage.
int main(int argc,char**argv){
    assert(argc>=4 && argc<=6);int count=std::stoi(argv[1]),hbits=std::stoi(argv[2]),tagbits=std::stoi(argv[3]);
    assert(hbits>=8 && hbits<=32 && tagbits>=0 && tagbits<hbits);
    std::ifstream random("/dev/urandom",std::ios::binary);Mix f(64);
    std::optional<Matrix> B;std::optional<SliceCounter> slices;
    if(argc>=5 && std::string(argv[4])!="-"){assert(hbits==32);B.emplace(f,argv[4]);slices.emplace(*B);std::cout<<"anchor,selector,seeds,m,b,physical,visited,survive\n";}
    else std::cout<<"anchor,selector,highbits,tagbits,bins,distinct,seconds\n";
    size_t targets=U(1)<<(hbits-tagbits);U wanted=mask(hbits)^mask(hbits-tagbits);
    for(int j=0;j<count;j++){
        I anchor,selector;
        if(argc==6){std::cin>>anchor>>selector;assert(std::cin);}
        else{random.read((char*)&anchor,4);random.read((char*)&selector,4);assert(random);}
        selector&=wanted;std::vector<U> bitmap((targets+63)/64);auto st=Clock::now();
        for(U i=0;i<(U(1)<<hbits);i+=8){
            auto X=across64(eight_full_words(i,anchor,32),G);
            unsigned match=_mm512_cmpeq_epi64_mask(_mm512_and_si512(X,_mm512_set1_epi64(wanted)),_mm512_set1_epi64(selector));
            if(match){
                alignas(64) U val[8];_mm512_store_si512(val,X);
                while(match){
                    int k=std::countr_zero(match);match&=match-1;U tag=val[k]&(targets-1);
                    if(i<65536)assert(val[k]==f.w(f.unw(((i+k)<<32)|anchor)+G));
                    if(slices)slices->add(((i+k)<<32)|anchor,val[k]);
                    else bitmap[tag/64]|=U(1)<<(tag%64);
                }
            }
        }
        if(slices){slices->write(anchor,selector);std::cout.flush();continue;}
        U hits=0;for(auto x:bitmap)hits+=std::popcount(x);
        std::cout<<anchor<<','<<selector<<','<<hbits<<','<<tagbits<<','<<targets<<','<<hits<<','<<seconds(st)<<std::endl;
    }
}
