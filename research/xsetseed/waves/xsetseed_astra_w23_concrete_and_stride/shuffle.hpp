#pragma once
#include <immintrin.h>

struct ShuffleWork {
    Wide blocks=0, posts=0, leftLoads=0, rowLoads=0, batches=0, singleton=0, checks=0, hits=0;
};

struct ShuffleJoin {
    using Row=std::array<unsigned char,32>;
    alignas(32) std::array<Row,256> first{},second{};
    const WordJoin& grid;

    explicit ShuffleJoin(const WordJoin& w):grid(w) {
        if(w.k!=6 || w.active!=3 || w.low!=16)throw std::runtime_error("shuffle plan requires cut 6");
        for(auto a:w.A)if(a.bins!=16)throw std::runtime_error("shuffle plan requires 16 bins");
        auto near=[&](unsigned l,unsigned h,int axis){
            unsigned d=(l-h)&15;
            return std::min(d,16-d)<=w.radius[axis];
        };
        for(unsigned h=0;h<256;h++)for(unsigned l=0;l<256;l++){
            if(near(l&15,h&15,0)&&near(l>>4,h>>4,1))
                first[h][l>>3]|=1u<<(l&7);
            if(near(l&15,h&15,2)&&((w.allowed[h>>4]>>(l>>4))&1))
                second[h][l>>3]|=1u<<(l&7);
        }
    }
    static std::pair<unsigned,unsigned> codes(Tag t){
        return {t.bin[0]|(t.bin[1]<<4),t.bin[2]|(t.low<<4)};
    }
    template<class Emit> void run(const Section& s,ShuffleWork& st,Emit emit)const{
        Model f(64);Pair root=s.root;
        if(s.l.empty()||s.l.size()>64||s.r.empty())throw std::runtime_error("invalid cut-six section");
        // Padded lanes have zero membership bits in both tables.
        alignas(64) std::array<std::array<unsigned char,64>,4> left{};
        const U blocks=1ull<<s.outer.size();
        for(U block=0;block<blocks;block++){
            ++st.blocks;st.posts+=s.l.size()+s.r.size();
            for(unsigned i=0;i<s.l.size();i++){
                auto [a,b]=codes(grid.tag(root.l^s.l[i].l,false));
                left[0][i]=a>>3;left[1][i]=1u<<(a&7);
                left[2][i]=b>>3;left[3][i]=1u<<(b&7);
            }
            auto check=[&](unsigned i,unsigned j){
                for(auto sh:s.shared){
                    Pair p=root^s.l[i]^s.r[j]^sh;
                    U seed=f.u(p.l);++st.checks;
                    if(f.f(seed+G)==p.h){emit(seed);++st.hits;}
                }
            };
            if(s.l.size()==1){
                for(unsigned j=0;j<s.r.size();j++){
                    auto [a,b]=codes(grid.tag(root.h^s.r[j].h,true));
                    bool okA=(first[a][left[0][0]]&left[1][0])!=0;
                    bool okB=(second[b][left[2][0]]&left[3][0])!=0;
                    ++st.singleton;if(okA&okB)check(0,j);
                }
            }else{
                __m512i ai=_mm512_load_si512(left[0].data()),ab=_mm512_load_si512(left[1].data());
                __m512i bi=_mm512_load_si512(left[2].data()),bb=_mm512_load_si512(left[3].data());
                st.leftLoads+=4;st.rowLoads+=2*s.r.size();st.batches+=s.r.size();
                for(unsigned j=0;j<s.r.size();j++){
                    auto [a,b]=codes(grid.tag(root.h^s.r[j].h,true));
                    // Keep the two left membership vectors resident across right records.
                    asm("" : "+v"(ab),"+v"(bb));
                    __m512i ar=_mm512_broadcast_i64x4(_mm256_load_si256(reinterpret_cast<const __m256i*>(first[a].data())));
                    __m512i br=_mm512_broadcast_i64x4(_mm256_load_si256(reinterpret_cast<const __m256i*>(second[b].data())));
                    __mmask64 hit=_mm512_test_epi8_mask(_mm512_permutexvar_epi8(ai,ar),ab);
                    U bits=_mm512_mask_test_epi8_mask(hit,_mm512_permutexvar_epi8(bi,br),bb);
                    while(bits){unsigned i=std::countr_zero(bits);bits&=bits-1;check(i,j);}
                }
            }
            if(block+1<blocks)root=root^s.outer[std::countr_zero(block+1)];
        }
    }
};
