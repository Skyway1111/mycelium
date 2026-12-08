#include "../xsetseed_astra_comb1/common.hpp"
#include "../xsetseed_astra_comb1/lanes.hpp"
#include <immintrin.h>
int main(int argc,char**argv){
    assert(argc==2);
    int bits=std::stoi(argv[1]);bool native=bits==64;Mix f(bits);
    U left,right,anchor,tag;int w,keep;
    while(std::cin>>w>>left>>right>>anchor>>keep>>tag){
        int free=bits-std::popcount(left);assert(free==std::popcount(right) && free>=8 && keep<=free);
        U fill=f.m^left,base=_pdep_u64(anchor,left),tagmask=_pdep_u64(mask(free)^mask(keep),right),tagval=_pdep_u64(tag<<keep,right);
        std::vector<U> hits(((U(1)<<keep)+63)/64);
        alignas(64) U spread[256];for(U i=0;i<256;i++)spread[i]=_pdep_u64(i,fill);
        auto st=Clock::now();U retained=0;
        for(U i=0;i<(U(1)<<free);i+=256){
            auto base8=_mm512_set1_epi64(base|_pdep_u64(i,fill));
            for(int j=0;j<256;j+=8){
                auto x=_mm512_or_si512(base8,_mm512_load_si512(spread+j));
                if(!w)x=_mm512_mullo_epi64(x,_mm512_set1_epi64(inverse(K2)));
                auto y=across64(x,G);
                if(!w)y=_mm512_mullo_epi64(y,_mm512_set1_epi64(K2));
                if(!native){
                    alignas(64) U scalar[8];
                    for(int h=0;h<8;h++){
                        U l=base|_pdep_u64(i+j+h,fill);
                        scalar[h]=w?f.w(f.unw(l)+G):f.x(f.unx(l)+G);
                    }
                    y=_mm512_load_si512(scalar);
                }
                auto selected=_mm512_cmpeq_epi64_mask(_mm512_and_si512(y,_mm512_set1_epi64(tagmask)),_mm512_set1_epi64(tagval));
                if(i==0){alignas(64) U check[8];_mm512_store_si512(check,y);
                    for(int h=0;h<8;h++){U l=base|_pdep_u64(j+h,fill);assert(check[h]==(w?f.w(f.unw(l)+G):f.x(f.unx(l)+G)));}}
                if(selected){
                    alignas(64) U tmp[8];_mm512_store_si512(tmp,y);retained+=std::popcount(selected);
                    while(selected){int bit=std::countr_zero(selected);selected&=selected-1;U bin=_pext_u64(tmp[bit],right^tagmask);hits[bin>>6]|=U(1)<<(bin&63);}
                }
            }
        }
        U occupied=0;for(U z:hits)occupied+=std::popcount(z);
        std::cout<<bits<<','<<w<<','<<left<<','<<right<<','<<anchor<<','<<keep<<','<<tag<<','<<retained<<','<<occupied<<','<<seconds(st)<<std::endl;
    }
}
