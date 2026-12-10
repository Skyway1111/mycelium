#include "common.hpp"
#include <chrono>
#include <sys/mman.h>
#include <string>

// A dyadic left half contributes to exactly one hyperplane parity. This
// accumulates all degree-(k-1) coefficients in O(2^k) word operations.
template<int k, class Fn> U tree(U base, U* moments, Fn& eval) {
    if constexpr(k==0) return eval(base);
    else {
        U left=tree<k-1>(base,moments,eval);
        U right=tree<k-1>(base+(U(1)<<(k-1)),moments,eval);
        moments[k-1]^=left;
        return left^right;
    }
}
template<class Fn> U moments(int k,U* sums,Fn eval) {
    if(k<8) {
        U all=0;
        for(U x=0;x<(U(1)<<k);++x){U y=eval(x);all^=y;for(int j=0;j<k;++j)if(!(x&(U(1)<<j)))sums[j]^=y;}
        return all;
    }
    std::array<U,64> partial{};
    for(U base=0;base<(U(1)<<k);base+=256) {
        U value=tree<8>(base,sums,eval), count=(base>>8)+1;
        for(int i=8;;++i) {
            if(count&1){partial[i]=value;if(i<k)sums[i]^=value;break;}
            value^=partial[i]; count>>=1;
        }
    }
    return partial[k];
}

void degrees(int n) {
    Mix m(n); Matrix project(n);
    std::array<U,64> z{};
    U total=moments(n,z.data(),[&](U u) {return m.f(u) | (m.f((u+G)&m.mask)<<32);});
    assert(!total);
    U ftop=0, htop=0;
    for(int j=0;j<n;++j){
        ftop|=uint32_t(z[j]); htop|=project((Wide(z[j]>>32)<<64)|uint32_t(z[j]));
    }
    std::cout<<"degree32 "<<n<<" H_topmask "<<std::hex<<htop<<" F_topmask "<<ftop<<std::dec<<" F";
    for(int i=0;i<n;++i) {
        if((ftop>>i)&1){std::cout<<" "<<n-1;continue;}
        int d=m.b+i;
        assert(d<n);
        std::array<U,64> local{};
        auto eval=[&](U v){U y=v*K1&m.mask; return (y^(y>>m.b))*K2;};
        U sum=moments(d,local.data(),eval), leading=0;
        for(int j=0;j<d;++j)leading|=local[j];
        if((sum>>i)&1)std::cout<<" "<<d;
        else if((leading>>i)&1)std::cout<<" "<<d-1;
        else{
            assert(d<=24);
            std::vector<uint8_t> truth(size_t(1)<<d);
            for(size_t v=0;v<truth.size();++v)truth[v]=(eval(v)>>i)&1;
            for(size_t h=1;h<truth.size();h*=2)
                for(size_t s=0;s<truth.size();s+=2*h)
                    for(size_t j=s;j<s+h;++j)truth[j+h]^=truth[j];
            int deg=1;
            for(size_t s=0;s<truth.size();++s)if(truth[s])deg=std::max(deg,std::popcount(s));
            std::cout<<" "<<deg;
        }
    }
    std::cout<<"\n"; assert(htop==m.mask);
}
void row(int n) {
    Mix m(n); Matrix project(n);
    const U size=U(1)<<n;
    auto* memory=mmap(nullptr,2*size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    assert(memory!=MAP_FAILED); madvise(memory,2*size,MADV_HUGEPAGE);
    auto* hist=static_cast<uint8_t*>(memory);
    auto* stage=static_cast<int16_t*>(memory);
    const int split=std::min(12,n-4), page=1<<split, lane=64;
    U hits[3]{},targets[3]{0,project(m.graph(2026&m.mask)),m.mask};
    for(U u=0;u<size;++u){
        U h=project(m.graph(u));
        assert(hist[h]!=255); ++hist[h];
        for(int j=0;j<3;++j)hits[j]+=h==targets[j];
    }
    int maxbin=0;
    for(int j=0;j<3;++j)assert(hits[j]==hist[targets[j]]);
    std::vector<int32_t> temp(page);
    for(U end=size;end;end-=page) {
        U off=end-page;
        for(int j=0;j<page;++j){maxbin=std::max(maxbin,int(hist[off+j]));temp[j]=int(hist[off+j])-1;}
        for(int h=1;h<page;h*=2)
            for(int s=0;s<page;s+=2*h)
                for(int j=s;j<s+h;++j){int a=temp[j],b=temp[j+h];temp[j]=a+b;temp[j+h]=a-b;}
        for(int j=0;j<page;++j){assert(std::abs(temp[j])<=32767);stage[off+j]=temp[j];}
    }
    U best=0,count=0,mask=0, high=size/page;
    std::vector<int32_t> slab(high*lane);
    for(int lowmask=0;lowmask<page;lowmask+=lane) {
        for(U hi=0;hi<high;++hi)for(int l=0;l<lane;++l)slab[hi*lane+l]=stage[hi*page+lowmask+l];
        // Before this pass bound every intermediate by the l1 norm of its column.
        for(int l=0;l<lane;++l){
            uint64_t sum=0; for(U hi=0;hi<high;++hi)sum+=std::abs(slab[hi*lane+l]);
            assert(sum<=INT32_MAX);
        }
        for(U h=lane;h<slab.size();h*=2)
            for(U s=0;s<slab.size();s+=2*h)
                for(U j=s;j<s+h;++j){int a=slab[j],b=slab[j+h];slab[j]=a+b;slab[j+h]=a-b;}
        for(U hi=0;hi<high;++hi)for(int l=0;l<lane;++l){
            U value=std::abs(slab[hi*lane+l]), c=hi*page+lowmask+l;
            if(!c){assert(!value);continue;}
            if(value>best){best=value;count=0;mask=c;}
            count+=value==best;
        }
    }
    munmap(memory,2*size);
    // Independent direct sum over the complete domain for the winning mask.
    int64_t check=0;
    for(U u=0;u<size;++u)check+=1-2*int(parity(project(m.graph(u))&mask));
    assert(U(std::abs(check))==best);
    std::cout<<"row32 "<<n<<" "<<best<<" "<<count<<" "<<std::hex<<mask<<std::dec<<" maxbin "<<maxbin<<" searched "<<size<<"\n";
}
int main(int argc,char** argv){
    if(argc!=3)return 2;
    int n=std::stoi(argv[2]);assert(n<=32&&n>=12);
    std::string mode=argv[1];
    if(mode=="row")row(n);else if(mode=="degrees")degrees(n);else return 2;
}
