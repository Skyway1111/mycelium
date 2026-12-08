// Shared CPU arithmetic from ../xsetseed_astra_comb1/lanes.hpp
#pragma once
#include <immintrin.h>
inline __m512i eight_full_words(U i,U anchor,int shared){
    auto hi=_mm512_setr_epi64(i,i+1,i+2,i+3,i+4,i+5,i+6,i+7);
    return _mm512_or_si512(_mm512_sll_epi64(hi,_mm_cvtsi64_si128(shared)),_mm512_set1_epi64(anchor));
}
inline __m512i across64(__m512i w,U offset){
    auto x=_mm512_xor_si512(w,_mm512_srli_epi64(w,27));
    x=_mm512_xor_si512(x,_mm512_srli_epi64(x,54));
    x=_mm512_mullo_epi64(x,_mm512_set1_epi64(inverse(K1)));
    x=_mm512_xor_si512(x,_mm512_srli_epi64(x,30));
    x=_mm512_xor_si512(x,_mm512_srli_epi64(x,60));
    x=_mm512_add_epi64(x,_mm512_set1_epi64(offset));
    x=_mm512_mullo_epi64(_mm512_xor_si512(x,_mm512_srli_epi64(x,30)),_mm512_set1_epi64(K1));
    return _mm512_xor_si512(x,_mm512_srli_epi64(x,27));
}
