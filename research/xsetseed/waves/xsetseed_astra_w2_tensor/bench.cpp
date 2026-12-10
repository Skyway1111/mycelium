#include "../xsetseed_astra_comb1/common.hpp"
#include <immintrin.h>
struct Answers{std::vector<U> found;U groups=0,paired=0;};
int main(int argc,char**argv){
    int bits=std::stoi(argv[1]);assert(bits>=4 && bits<=27);
    Mix f(64);Matrix matrix(f,"../xsetseed_astra_comb1/matrix64");
    U chain=(U(1)<<63)|(U(1)<<33)|8;
    // The independent coset coordinates exclude the raw top bit.
    U free=mask(bits);free^=U(1)<<(bits-1);free|=U(1)<<33;
    std::mt19937_64 rng(742903);
    std::cout<<"trial,free,groups,paired,answers,brute_seconds,fold_seconds\n";
    for(int rep=0;rep<7;rep++){
        U base=(rep==0?matrix.plant:rng())&~(free| (U(1)<<63));
        auto source=Clock::now();Answers brute,fold;
        auto hit=[&](U u,U x,U y, Answers &out){if(!matrix.fail(x,y))out.found.push_back(u);};
        for(U j=0;j<(U(1)<<bits);j++){
            U u=base|_pdep_u64(j,free),v=u^chain;
            hit(u,f.x(u),f.x(u+G),brute);hit(v,f.x(v),f.x(v+G),brute);
        }
        double tb=seconds(source);source=Clock::now();
        for(U j=0;j<(U(1)<<bits);j++){
            U u=base|_pdep_u64(j,free),v=u^chain;
            U wl=f.w(u),wr=f.w(u+G),xl=K2*wl,xr=K2*wr;
            hit(u,xl,xr,fold);fold.groups++;
            if(((v+G)^(u+G))==chain){
                fold.paired++;
                auto mate=[](U x,U w){U d=K2<<36;return x+(U(1)<<63)+((w>>36&1)?-d:d);};
                hit(v,mate(xl,wl),mate(xr,wr),fold);
            }else{fold.groups++;hit(v,f.x(v),f.x(v+G),fold);}
        }
        double tf=seconds(source);assert(brute.found==fold.found);
        std::cout<<rep<<','<<bits+1<<','<<fold.groups<<','<<fold.paired<<','<<brute.found.size()<<','<<tb<<','<<tf<<std::endl;
    }
}
