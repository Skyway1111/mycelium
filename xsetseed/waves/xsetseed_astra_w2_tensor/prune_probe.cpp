#include "../xsetseed_astra_comb1/common.hpp"
#include <immintrin.h>
int main(int argc,char**argv){
    Mix f(16);std::mt19937 rng(611);std::vector<unsigned> pts(65536),hist(65536);
    for(int w:{0,1}){
        for(unsigned i=0;i<65536;i++)pts[i]=(w?f.w(i):f.x(i))|((w?f.w(i+G):f.x(i+G))<<16);
        unsigned wide=0,narrow=0,minim=65536,samples=5000;
        for(unsigned i=0;i<samples;i++){
            unsigned s;do{s=rng();}while(std::popcount(s)!=16);
            std::fill(hist.begin(),hist.end(),0);U coll=0;unsigned image=0;
            for(auto v:pts){auto &cell=hist[_pext_u32(v,s)];coll+=cell++;image+=cell==1;}
            U threshold=(w?3*65536-6*16991:2*65536-3*(argc>1?std::stoi(argv[1]):27866));narrow+=coll>=std::min<U>(65535,threshold);wide+=coll>=threshold;minim=std::min(minim,image);
        }
        std::cout<<w<<','<<samples<<','<<narrow<<','<<wide<<','<<minim<<std::endl;
    }
}
