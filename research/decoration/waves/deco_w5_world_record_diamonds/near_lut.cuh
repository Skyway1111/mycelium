#pragma once
namespace nearby {
using namespace lattice;
constexpr unsigned residues=1<<16,bins=512,binWidth=residues/bins,ratios=1<<14;
// For q = B/A mod 65536, index sorted z values whose q*z can fall within R of rhs/A.
// The narrow table is only a necessary condition. The full modular equation certifies each hit.
struct Lut{std::vector<unsigned> spans;std::vector<short> zs;};
Lut build(int radius){
    int len=2*radius+1;
    Lut table{std::vector<unsigned>(ratios*bins),std::vector<short>(ratios*len)};
    std::vector<std::pair<int,short>> ordered(len);
    for(unsigned key=0;key<ratios;key++){
        unsigned q=key*2+1;
        for(int z=-radius;z<=radius;z++)ordered[z+radius]={unsigned(q*z)&65535,short(z)};
        std::sort(ordered.begin(),ordered.end());
        for(int i=0;i<len;i++)table.zs[key*len+i]=ordered[i].second;
        auto lower=[&](int v){return int(std::lower_bound(ordered.begin(),ordered.end(),std::pair<int,short>{v,-32768})-ordered.begin());};
        for(unsigned bin=0;bin<bins;bin++){
            int lo=(bin*binWidth-radius)&65535,hi=(bin*binWidth+binWidth-1+radius)&65535;
            int first=lower(lo),end=lower(hi+1),count=end-first+(hi<lo?len:0);
            table.spans[key*bins+bin]=unsigned(first==len?0:first)|(unsigned(count)<<12);
        }
    }
    return table;
}
struct Hit{u64 w;int x,z;};
__device__ void checkNear(u64 w,u64 rhs,Coefficients ab,int radius,const unsigned*spans,const short*zs,Hit*out,unsigned*used){
    unsigned a=unsigned(ab.a),inv=(3*a)^2;inv*=2-a*inv;inv*=2-a*inv;
    unsigned q=unsigned(ab.b*inv)&65535,r=unsigned(rhs*inv)&65535;
    bool flip=q>32768;if(flip)q=65536-q;
    unsigned key=q>>1,span=spans[key*bins+r/binWidth],idx=span&4095,amount=span>>12,len=2*radius+1;
    for(unsigned j=0;j<amount;j++){
        int z=zs[key*len+idx],x=int(short(r-q*unsigned(z)));if(flip)z=-z;
        if(abs(x)<=radius && ((ab.a*u64(x)+ab.b*u64(z))&mask)==rhs){
            unsigned slot=atomicAdd(used,1u);if(slot<4096)out[slot]={w,x,z};
        }
        if(++idx==len)idx=0;
    }
}
}
