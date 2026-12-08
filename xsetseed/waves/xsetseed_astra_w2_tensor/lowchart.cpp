#include "../xsetseed_astra_comb1/common.hpp"
#include <immintrin.h>
struct Node{unsigned v,z,states;};
int main(int argc,char **argv){
    unsigned n=std::stoi(argv[1]),k=std::stoi(argv[2]);int a=(30*n+32)/64;
    std::vector<Node> arr{{0,0,3}};
    for(unsigned i=0;i<k;i++){
        unsigned jump[16][4]={};int g=G>>i&1,h=G>>(i+a)&1;
        for(int st=1;st<16;st++)for(int c=0;c<2;c++)for(int d=0;d<2;d++)if(st>>(2*c+d)&1){
            for(int x=0;x<2;x++)for(int y=0;y<2;y++){
                int z=x^y,j=z|((z^g^h^c^d)<<1);
                jump[st][j]|=1<<(((x+g+c)/2)*2+(y+h+d)/2);
            }
        }
        std::vector<Node> nx;nx.reserve(arr.size()*4);
        for(auto p:arr)for(unsigned j=0;j<4;j++)if(auto t=jump[p.states][j])nx.push_back({p.v|((j&1)<<i),p.z|((j>>1)<<i),t});
        arr.swap(nx);
    }
    std::vector<unsigned> y; y.reserve(arr.size());for(auto p:arr)y.push_back((K1*p.v&mask(k))|((K1*p.z&mask(k))<<k));
    arr={};unsigned l,r;
    while(std::cin>>l>>r){
        unsigned s=l|(r<<k);std::vector<U> hit((U(1)<<std::popcount(s))/64);
        for(unsigned val:y){unsigned q=_pext_u32(val,s);hit[q>>6]|=U(1)<<(q&63);}
        U count=0;for(auto v:hit)count+=std::popcount(v);
        std::cout<<k<<','<<l<<','<<r<<','<<count<<','<<y.size()<<std::endl;
    }
}
