#include "../xsetseed_astra_comb1/common.hpp"
#include <immintrin.h>
#include <set>
int main(int argc,char**argv){
    int n=std::stoi(argv[1]);Mix f(n);bool w=std::stoi(argv[2]);int sample=std::stoi(argv[3]);U fixed=U(1)<<sample,N=U(1)<<n;
    U base;std::vector<U> pts(fixed),seen((N+63)/64);std::vector<unsigned>dirty;dirty.reserve(fixed);
    std::mt19937_64 rng(12017+n);std::vector<unsigned> ids;ids.reserve(fixed);std::set<unsigned> have;
    if(fixed==N){for(unsigned j=0;j<N;j++)ids.push_back(j);}
    else while(ids.size()<fixed){unsigned j=rng()&f.m;if(have.insert(j).second)ids.push_back(j);}
    for(U i=0;i<fixed;i++){U u=ids[i];pts[i]=(w?f.w(u):f.x(u))|((w?f.w(u+G):f.x(u+G))<<n);}
    auto score=[&](U s){
        U collisions=0;
        for(U v:pts){
            U q=_pext_u64(v,s);auto &block=seen[q>>6];if(!block)dirty.push_back(q>>6);
            U one=U(1)<<(q&63);collisions+=(block&one)!=0;block|=one;
        }
        for(auto k:dirty)seen[k]=0;dirty.clear();return fixed-collisions;
    };
    std::set<U> tested;
    while(std::cin>>base){
        U current=base,cur=score(current);
        for(int it=0;it<12;it++){
            U best=current,bval=cur;
            for(int j=0;j<2*n;j++)if(current>>j&1)for(int k=0;k<2*n;k++)if(!(current>>k&1)){
                U next=current^(U(1)<<j)^(U(1)<<k);
                if(tested.insert(next).second){U val=score(next);
                    if(val<bval){bval=val;best=next;}
                }
            }
            if(current==best)break;
            current=best;cur=bval;
        }
        std::cout<<n<<','<<w<<','<<sample<<','<<base<<','<<current<<','<<cur<<','<<tested.size()<<std::endl;
    }
}
