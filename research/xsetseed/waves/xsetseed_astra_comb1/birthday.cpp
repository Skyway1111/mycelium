#include "common.hpp"
#include <cmath>
#include <set>
// Each replicate uses independent raw kernel randomness, including all high completions.
int main(int argc,char**argv){
    assert(argc>=2);int repeats=std::stoi(argv[1]);Mix f(64);
    std::ifstream random("/dev/urandom",std::ios::binary);
    std::set<std::pair<int,int>> cuts;
    for(int k=1;k<64;k++)cuts.emplace(k,k);
    for(int l=1;l<64;l++)cuts.emplace(l,64-l);
    std::cout<<"l,h,longside,t,replicates,clean\n";
    for(auto [l,h]:cuts){
        int a=std::max(l,h),b=std::min(l,h),bits=std::min(b,64-a);
        int t=std::max(2,int(std::ceil(std::exp2(bits/2.0))));
        size_t cap=std::bit_ceil(size_t(t)*3);std::vector<U> hash(cap);
        std::vector<unsigned> epoch(cap);std::vector<I> choices(t);
        int clean=0;
        for(int j=1;j<=repeats;j++){
            U anchor;random.read((char*)&anchor,sizeof(anchor));
            // When a<32 there are more than 32 free bits: use 64 independent random bits.
            std::vector<U> wide;
            if(a<32){wide.resize(t);random.read((char*)wide.data(),t*sizeof(U));}
            else random.read((char*)choices.data(),t*sizeof(I));
            assert(random);anchor&=mask(a);
            bool distinct=true;
            for(int k=0;k<t;k++){
                U hi=a<32?wide[k]:choices[k];
                U full=anchor|(hi<<a),u=f.unw(full);
                U y=f.w(u+(l>=h?G:-G))&mask(b);
                size_t ix=(y*0x9e3779b97f4a7c15ull)>>(64-std::countr_zero(cap));
                while(epoch[ix]==unsigned(j) && hash[ix]!=y)ix=(ix+1)&(cap-1);
                if(epoch[ix]==unsigned(j)){distinct=false;break;}
                hash[ix]=y;epoch[ix]=j;
            }
            clean+=distinct;
        }
        std::cout<<l<<','<<h<<','<<(l>=h?'L':'H')<<','<<t<<','<<repeats<<','<<clean<<std::endl;
    }
}

