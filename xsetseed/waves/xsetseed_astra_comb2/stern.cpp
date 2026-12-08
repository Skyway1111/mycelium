#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
using U=uint64_t;using W=__uint128_t;
struct Basis{
    std::array<W,128> piv{};std::vector<W> originals;
    void add(W z){W w=z;while(w){U h=U(w>>64);int i=h?63+std::bit_width(h):std::bit_width(U(w))-1;if(piv[i])w^=piv[i];else{piv[i]=w;originals.push_back(z);return;}}}
};
int main(int argc,char**argv){
    int repeats=std::stoi(argv[1]);std::array<W,64> orig;
    for(auto& w:orig){U l,h;std::cin>>l>>h;w=(W(h)<<64)|l;}
    std::array<int,128> perm;std::iota(perm.begin(),perm.end(),0);
    std::mt19937_64 rng(27651);std::array<Basis,19> weights;std::array<std::vector<W>,512> bucket;
    for(int r=0;r<repeats;r++){
        auto b=orig;std::shuffle(perm.begin(),perm.end(),rng);
        int i=0,j=0;
        while(i<64){int col=perm[j++],p=i;while(p<64 && !(b[p]>>col&1))p++;
            if(p==64)continue;std::swap(b[i],b[p]);for(int a=0;a<64;a++)if(a!=i && (b[a]>>col&1))b[a]^=b[i];i++;}
        if(j+9>128)continue;
        std::array<int,64> tag{};
        for(int k=0;k<64;k++)for(int a=0;a<9;a++)tag[k]|=int(b[k]>>perm[j+a]&1)<<a;
        for(auto& v:bucket)v.clear();
        for(int l:{0,32})for(int p=l;p<l+32;p++)for(int q=p+1;q<l+32;q++)for(int s=q+1;s<l+32;s++){
            W z=b[p]^b[q]^b[s];auto& same=bucket[tag[p]^tag[q]^tag[s]];
            if(l==0)same.push_back(z);
            else for(W y:same){W x=y^z;int wt=std::popcount(U(x))+std::popcount(U(x>>64));
                if(wt<=18 && weights[wt].originals.size()<64)weights[wt].add(x);}
        }
    }
    Basis full;for(auto& b:weights)for(W x:b.originals)full.add(x);
    for(W x:full.originals)std::cout<<U(x)<<' '<<U(x>>64)<<'\n';
    return full.originals.size()!=64;
}
