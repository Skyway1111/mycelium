// Count identical full-word instances in two exhaustive traversals.
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#ifdef __AVX512VPOPCNTDQ__
#include <immintrin.h>
#endif
#include <iostream>
#include <stdexcept>
#include <vector>
using U=uint64_t;
constexpr U G=0x9e3779b97f4a7c15ULL,K1=0xbf58476d1ce4e5b9ULL,K2=0x94d049bb133111ebULL;
constexpr U inverse(U x){U z=1;for(int i=0;i<6;i++)z*=2-x*z;return z;}
U mix(U u){U y=K1*(u^(u>>30));return K2*(y^(y>>27));}
U middle(U x){U w=inverse(K2)*x;return w^(w>>27)^(w>>54);}
U first_inverse(U y){U v=inverse(K1)*y;return v^(v>>30)^(v>>60);}
struct Table{
    std::vector<U> rows;
    std::vector<uint8_t> index;
    Table(){
        std::ifstream f("D36.bin",std::ios::binary);
        std::array<U,5> h{};
        f.read(reinterpret_cast<char*>(h.data()),40);
        if(!f || h[0]!=64 || h[1]!=36 || h[2]!=17)throw std::runtime_error("invalid D36.bin");
        rows.resize(h[3]*2048);index.resize(h[4]);
        f.read(reinterpret_cast<char*>(rows.data()),rows.size()*8);
        f.read(reinterpret_cast<char*>(index.data()),index.size());
        if(!f)throw std::runtime_error("truncated D36.bin");
    }
    bool contains(U d)const{
        U id=index[(d>>17)&524287];
        return (rows[id*2048+((d>>6)&2047)]>>(d&63))&1;
    }
};
struct Matrix{
    std::array<U,64> cols{},rows{};
    std::array<std::array<U,256>,8> bytes{};
    Matrix(){
        // Dense invertible product of 64 elementary row additions in each pass.
        for(int i=0;i<64;i++)rows[i]=U(1)<<i;
        U s=0x323b7629bdacddf3ULL;
        auto draw=[&](){s^=s<<13;s^=s>>7;s^=s<<17;return s;};
        for(int j=0;j<12;j++)for(int i=0;i<64;i++)rows[i]^=rows[(i+1+draw()%63)%64];
        for(int j=0;j<64;j++)for(int i=0;i<64;i++)
            cols[j]|=((rows[i]>>j)&1)<<i;
        for(int j=0;j<8;j++)for(int b=1;b<256;b++)
            bytes[j][b]=bytes[j][b&(b-1)]^cols[j*8+std::countr_zero(unsigned(b))];
    }
    U apply(U x)const{U z=0;for(int j=0;j<8;j++)z^=bytes[j][(x>>(8*j))&255];return z;}
};
constexpr U target_seed=0x641a31f62d5c9bf7ULL;
template<class F> void measure(const char* name,F f,U limit){
    auto now=std::chrono::steady_clock::now;
    auto begin=now();
    auto [hits,probes]=f();
    double sec=std::chrono::duration<double>(now()-begin).count();
    std::cout<<"{\"method\":\""<<name<<"\",\"candidates\":"<<limit<<",\"seconds\":"<<sec
             <<",\"solutions\":"<<hits<<",\"dictionary_probes\":"<<probes<<"}\n";
    if(!hits)throw std::runtime_error("missed planted word");
}
int main(int argc,char** argv){
    int p=argc>1?std::atoi(argv[1]):16;if(p<1||p>40)return 2;
    U limit=U(1)<<p;
    Matrix mat;Table table;
    U right=mix(target_seed+G),left=mix(target_seed),target=left^mat.apply(right);
    for(int rep=0;rep<3;rep++){
#if defined(__AVX512VPOPCNTDQ__) && defined(__AVX512DQ__)
        if(p>=8){
            auto splat=[](U v){return _mm512_set1_epi64(v);};
            auto vmix=[&](__m512i u){
                auto y=_mm512_mullo_epi64(splat(K1),u^_mm512_srli_epi64(u,30));
                return _mm512_mullo_epi64(splat(K2),y^_mm512_srli_epi64(y,27));
            };
            auto mid=[&](__m512i x){
                auto w=_mm512_mullo_epi64(x,splat(inverse(K2)));
                return w^_mm512_srli_epi64(w,27)^_mm512_srli_epi64(w,54);
            };
            measure("forward_stride_simd",[&](){
                alignas(64) U start[8];
                for(int j=0;j<8;j++)start[j]=target_seed+j*G;
                auto u=_mm512_load_si512(start),v=vmix(u);
                const auto lanes=_mm512_set_epi64(8,7,6,5,4,3,2,1);
                U hits=0;
                for(U i=0;i<limit;i+=8){
                    u=_mm512_add_epi64(u,splat(8*G));
                    auto next=vmix(u),h=_mm512_permutex2var_epi64(v,lanes,next);
                    auto diff=v^splat(target),bad=_mm512_setzero_si512();
                    for(int b=0;b<4;b++){
                        auto parity=_mm512_popcnt_epi64(h&splat(mat.rows[b]));
                        bad|=(_mm512_srlv_epi64(diff,splat(b))^parity)&splat(1);
                    }
                    unsigned live=_mm512_cmpeq_epi64_mask(bad,_mm512_setzero_si512());
                    if(live){
                        alignas(64) U hi[8],observed[8];
                        _mm512_store_si512(hi,h);_mm512_store_si512(observed,diff);
                        while(live){int j=std::countr_zero(live);live&=live-1;hits+=observed[j]==mat.apply(hi[j]);}
                    }
                    v=next;
                }
                return std::pair(hits,0);
            },limit);
            measure("inverse_graph_simd",[&](){
                alignas(64) U col[256];
                for(int i=0;i<256;i++)col[i]=mat.apply(i);
                U h=right,l=left,hits=0,probes=0;
                constexpr U bound=2*((U(1)<<34)-1);
                for(U i=0;i<limit;i+=256){
                    for(int j=0;j<256;j+=8){
                        auto x=splat(h)^_mm512_add_epi64(splat(j),_mm512_set_epi64(7,6,5,4,3,2,1,0));
                        auto xl=splat(l)^_mm512_load_si512(col+j);
                        auto y=mid(x),yl=mid(xl);
                        auto d=_mm512_mullo_epi64(splat(inverse(K1)),_mm512_sub_epi64(y,yl));
                        auto offset=_mm512_sub_epi64(d,splat(G-bound));
                        unsigned live=_mm512_cmple_epu64_mask(offset,splat(2*bound));
                        if(live){
                            alignas(64) U dh[8],hi[8],lo[8];
                            _mm512_store_si512(dh,d);_mm512_store_si512(hi,y);_mm512_store_si512(lo,yl);
                            while(live){
                                int b=std::countr_zero(live);live&=live-1;probes++;
                                if(table.contains(dh[b]))hits+=first_inverse(hi[b])-first_inverse(lo[b])==G;
                            }
                        }
                    }
                    int bit=8+std::countr_zero((i>>8)+1);h^=U(1)<<bit;l^=mat.cols[bit];
                }
                return std::pair(hits,probes);
            },limit);
        }
#endif
        measure("forward_stride_table",[&](){
            U u=target_seed,l=left,hits=0;
            for(U i=0;i<limit;i++){u+=G;U h=mix(u);hits+=(l^mat.apply(h))==target;l=h;}
            return std::pair(hits,0);
        },limit);
        measure("forward_stride_parity",[&](){
            U u=target_seed,l=left,hits=0;
            for(U i=0;i<limit;i++){
                u+=G;U h=mix(u),diff=l^target;l=h;
                if((std::popcount(h&mat.rows[0])^diff)&1)continue;
                if((std::popcount(h&mat.rows[1])^(diff>>1))&1)continue;
                hits+=diff==mat.apply(h);
            }
            return std::pair(hits,0);
        },limit);
        measure("inverse_graph_gray",[&](){
            constexpr U bound=2*((U(1)<<34)-1);
            U x=right,xl=left,hits=0,probes=0;
            for(U i=0;i<limit;i++){
                U y=middle(x),yl=middle(xl),d=inverse(K1)*(y-yl);
                if(d-(G-bound)<=2*bound){
                    probes++;
                    if(table.contains(d))hits+=(first_inverse(y)-first_inverse(yl))==G;
                }
                int j=std::countr_zero(i+1);
                x^=U(1)<<j;xl^=mat.cols[j];
            }
            return std::pair(hits,probes);
        },limit);
    }
}
