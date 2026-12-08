#include "common.hpp"
// Exact full-width sections of the language and positive witnesses for small square cuts.
int main(int argc,char**argv){
    assert(argc>=3);Mix f(64);std::string mode=argv[1];int k=std::stoi(argv[2]);
    if(mode=="square"){
        assert(k<=14);U total=U(1)<<(2*k);std::vector<U> bits((total+63)/64);U seen=0,probes=0;
        for(U i=0;seen<total && i<(U(1)<<34);i++){
            U u=i*0xd6e8feb86659fd93ull,tag=((f.w(u)&mask(k))<<k)|(f.w(u+G)&mask(k));
            U flag=U(1)<<(tag%64);seen+=!(bits[tag/64]&flag);bits[tag/64]|=flag;probes++;
        }
        std::cout<<"k,seeds,distinct,universe\n"<<k<<','<<probes<<','<<seen<<','<<total<<'\n';return 0;
    }
    // If k>=32, 64-k unknown high bits on the anchor side, equally many output bins.
    assert(k>=32 && k<64 && argc==5);
    U anchor=std::stoull(argv[3],nullptr,0)&mask(k),off=std::string(argv[4])=="L"?G:-G;
    U size=U(1)<<(64-k);std::vector<U> bits((size+63)/64);auto st=Clock::now();
    for(U i=0;i<size;i++){
        U w=anchor|(i<<k),u=f.unw(w),tag=f.w(u+off)&(size-1);
        bits[tag/64]|=U(1)<<(tag%64);
    }
    U count=0;for(U v:bits)count+=std::popcount(v);
    std::cout<<"anchor_bits,anchor,side,domain,distinct,seconds\n"<<k<<','<<anchor<<','<<argv[4]<<','<<size<<','<<count<<','<<seconds(st)<<'\n';
}

