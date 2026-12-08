#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

using U=std::uint64_t;

using Wide=__uint128_t;
std::string decimal(Wide x) {
    std::string s;do{s+=char('0'+x%10);x/=10;}while(x);
    return {s.rbegin(),s.rend()};
}

template<int h>
void certify() {
    constexpr int N=1<<h,words=(N*N+63)/64;
    using Bits=std::array<U,words>;
    std::vector<std::array<Bits,N>> neutral(N);
    for (int d=0;d<N;++d) for (int x=0;x<N;++x) {
        int y=(x+d)&(N-1);
        for (int x2=0;x2<N;++x2) {
            int y2=x2+y-x;
            if (y2<0||y2>=N) continue;
            int key=N*(y^y2)+(x^x2);
            neutral[d][x][key/64]|=1ull<<(key%64);
        }
    }
    for (int d=0;d<N;++d) for (int x=0;x<N;++x)
        if (neutral[d][x]!=neutral[(-d)&(N-1)][N-1-x]) throw std::runtime_error("complement certificate");
    Wide base=1;for (int i=1;i<=N;++i) base=base/std::gcd(U(base%i),U(i))*i;
    Wide inv[N+1]{};for (int i=1;i<=N;++i) inv[i]=base/i;
    Wide best2=0,best3=0;std::array<int,2> w2{};std::array<int,3> w3{};
    for (int a=0;a<=N/2;++a) for (int b=a;b<=N/2;++b) {
        std::array<std::array<unsigned,N+1>,N> hist{};Wide sum2=0;
        for (int x=0;x<N;++x) for (int y=0;y<N;++y) {
            Bits both;int count=0;
            for (int i=0;i<words;++i) {both[i]=neutral[a][x][i]&neutral[b][y][i];count+=std::popcount(both[i]);}
            sum2+=inv[count];
            if (count==1) {
                for (int c=b;c<=N/2;++c) hist[c][1]+=N;
                continue;
            }
            for (int c=b;c<=N/2;++c) for (auto& z:neutral[c]) {
                int num=0;for (int i=0;i<words;++i) num+=std::popcount(both[i]&z[i]);
                ++hist[c][num];
            }
        }
        if (sum2>best2) {best2=sum2;w2={a,b};}
        for (int c=b;c<=N/2;++c) {
            Wide sum=0;for (int i=1;i<=N;++i) sum+=hist[c][i]*inv[i];
            if (sum>best3) {best3=sum;w3={a,b,c};}
        }
    }
    std::cout<<"{\"bits\":"<<h<<",\"two_numerator\":"<<decimal(best2)<<",\"two_denominator\":"<<decimal(base*N*N)
        <<",\"two_deltas\":["<<w2[0]<<","<<w2[1]<<"],\"three_numerator\":"<<decimal(best3)
        <<",\"three_denominator\":"<<decimal(base*N*N*N)<<",\"three_deltas\":["<<w3[0]<<","<<w3[1]<<","<<w3[2]<<"]}\n";
}

int main() {
    certify<2>();certify<3>();certify<4>();certify<5>();certify<6>();
}
