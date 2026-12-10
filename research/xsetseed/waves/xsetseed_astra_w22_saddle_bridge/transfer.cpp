#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

// Costs are ceil-rounded multiples of 2^-40. Products use unsigned 128 bits.
using U = std::uint64_t;
using W = __uint128_t;
constexpr U scale = U(1) << 40;

std::string decimal(W a) {
    std::string s;
    do { s += char('0'+a%10); a/=10; } while(a);
    std::reverse(s.begin(),s.end());
    return s;
}
int main(int argc, char **argv) {
    int B = argc>1 ? std::stoi(argv[1]) : 20;
    bool upper = argc<3 || std::string(argv[2])=="upper";
    auto up = [upper](W x) -> U { return (x+(upper ? scale-1 : 0))/scale; };
    U root;
    if (!(std::cin>>root) || B<1 || B>26 || root<scale || root>2*scale) return 2;
    std::vector<U> powers(2*B+1,scale), cost((1u<<B)+1);
    for (unsigned j=1;j<powers.size();++j) powers[j]=up(W(powers[j-1])*root);
    W sum=0;
    for (unsigned t=1;t<cost.size();++t) {
        int width=std::bit_width(t-1u);
        U best=powers[2*(std::bit_width(t)-1)-std::countr_zero(t)];
        for(int k=1;k<width;++k) {
            unsigned Q=1u<<k, q=t>>k, r=t&(Q-1);
            U trial=up(W(cost[r])*cost[q+1]+W(cost[Q-r])*cost[q]);
            best=std::min(best,trial);
        }
        cost[t]=best;
        sum+=best;
        if(t>1 && std::has_single_bit(t))
            std::cout<<std::countr_zero(t)<<' '<<decimal(2*sum-best)<<' '<<decimal(W(t)*scale)<<'\n';
    }
}
