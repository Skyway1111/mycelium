#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <random>

using Word=unsigned long long;
#define __device__
#define __constant__
#define __forceinline__ inline
#include "gpu.inc"

template<class F> struct Query {
    Word transcript;
    const F* summary=nullptr;
    template<int n> unsigned bit() const {return -unsigned((transcript>>n)&1);}
    template<int n> unsigned feature() const {return -unsigned((summary->word[n/32]>>(n%32))&1);}
};

int main(){
    std::mt19937_64 rng(0x5080f00d);
    for(int test=0;test<4096;++test){
        Word raw[6]={rng(),rng()},out[2];
        if(!test)raw[0]=raw[1]=0;
        Word lo=raw[0],hi=raw[1];
        for(int i=0;i<2;++i){
            Word sum=lo+hi,r=std::rotl(sum,17),t=lo^hi;
            out[i]=r+lo;
            raw[2+i*2]=(lo&hi)|((lo|hi)&~sum);
            raw[3+i*2]=(lo&r)|((lo|r)&~out[i]);
            lo=std::rotl(lo,49)^t^(t<<21);hi=std::rotl(t,28);
        }
        for(unsigned i=0;i<std::size(observed);++i){
            auto& m=observation_masks[i];
            observed[i]=-unsigned((std::popcount(out[0]&m[0])^std::popcount(out[1]&m[1]))&1);
        }
        Word p=0;
        for(unsigned i=0;i<std::size(coordinates);++i){
            unsigned v=0;
            for(int k=0;k<6;++k)v^=std::popcount(raw[k]&coordinates[i][k]);
            p|=Word(v&1)<<i;
        }
        Query<Features> q{p};
        Features summary=summarize(q);q.summary=&summary;
        unsigned live=prune24(q,~0u);
        live=prune31(q,live);live=deep31(q,live);live=strong31(q,live);
        live=deep36(q,live);live=prune40(q,live);live=prune41(q,live);
        auto cold=summarize_cold(q);
        Word state[2]={};recover(Query<ColdFeatures>{p,&cold},state);
        if(live!=~0u||state[0]!=raw[0]){
            std::fprintf(stderr,"native transcript %d failed\n",test);
            return 1;
        }
    }
    std::puts("4096 planted native transcripts survived every compiled predicate and recovered their original low state word.");
}
