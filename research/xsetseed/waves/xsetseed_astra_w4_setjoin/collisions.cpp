#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using U=std::uint64_t;
using I=std::int64_t;

// Mask of positions where both possible incoming carries imply equality of the sum bit.
int forced(int d,int x,int bits) {
    int lo=0,hi=1,flags=0;
    for (int r=0;r<bits;++r) {
        int db=(d>>r)&1,xb=(x>>r)&1;
        if (lo==hi && lo==db) flags|=1<<r;
        lo=(lo+db+xb)>>1;hi=(hi+db+xb)>>1;
    }
    return flags;
}

int main(int argc,char**argv) {
    int bits=argc==2 ? std::stoi(argv[1]) : 7;
    if (bits<2||bits>10) return 1;
    int words=1<<bits,half=words/2;
    // Bit zero cannot be forced. Complementing both words exchanges carry 0 and 1.
    std::vector<std::vector<int>> supersets(half,std::vector<int>(half));
    for (int a=0;a<half;++a) {
        int d=2*a;
        for (int x=0;x<words;++x) {
            auto m=forced(d,x,bits);
            if (m!=forced((words-1)^d,(words-1)^x,bits) || (m&1)) return 1;
            ++supersets[a][m>>1];
        }
        for (int bit=1;bit<half;bit*=2)
            for (int j=0;j<half;++j) if (!(j&bit)) supersets[a][j]+=supersets[a][j|bit];
    }
    std::vector<I> weight(half),ab(half);I best2=0,best3=0;
    int w2[2]{},w3[3]{};
    for (int s=0;s<half;++s) {
        int card=std::popcount(unsigned(s));
        weight[s]=(card%2 ? -1ll : 1ll)*(1ll<<(bits-card));
    }
    for (int a=0;a<half;++a) for (int b=a;b<half;++b) {
        I sum2=0;
        for (int s=0;s<half;++s) {
            ab[s]=weight[s]*supersets[a][s]*supersets[b][s];sum2+=ab[s];
        }
        if (sum2>best2) {best2=sum2;w2[0]=a;w2[1]=b;}
        for (int c=b;c<half;++c) {
            I sum3=0;
            for (int s=0;s<half;++s) sum3+=ab[s]*supersets[c][s];
            if (sum3>best3) {best3=sum3;w3[0]=a;w3[1]=b;w3[2]=c;}
        }
    }
    auto literal=[&](int lanes,int* witness,I value) {
        if (bits>6) return true;
        I sum=0;
        for (int x=0;x<words;++x) for (int y=0;y<words;++y) {
            int m=forced(2*witness[0],x,bits)&forced(2*witness[1],y,bits);
            if (lanes==2) sum+=1ll<<(bits-std::popcount(unsigned(m)));
            else for (int z=0;z<words;++z)
                sum+=1ll<<(bits-std::popcount(unsigned(m&forced(2*witness[2],z,bits))));
        }
        return sum==value;
    };
    if (!literal(2,w2,best2)||!literal(3,w3,best3)) return 1;
    std::cout<<"{\"bits\":"<<bits<<",\"two_numerator\":"<<best2<<",\"two_denominator\":"<<(U(1)<<(3*bits))
             <<",\"two_masks\":["<<2*w2[0]<<","<<2*w2[1]<<"],\"three_numerator\":"<<best3
             <<",\"three_denominator\":"<<(U(1)<<(4*bits))<<",\"three_masks\":["<<2*w3[0]<<","<<2*w3[1]<<","<<2*w3[2]<<"]}\n";
}
