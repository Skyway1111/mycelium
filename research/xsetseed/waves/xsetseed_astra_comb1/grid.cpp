#include "common.hpp"
// Group by a low-left prefix, sort each group's right values by reversed bit order.
// A representative first adds right-prefix lengths beyond its predecessor's LCP.
int main(int argc,char**argv){
    assert(argc==3);int n=std::stoi(argv[1]);assert(n>0 && n<=28);Mix f(n);Matrix B(f,argv[2]);
    size_t size=U(1)<<n;std::vector<U> a(size),b(size);
    for(size_t j=0;j<size;j++){
        U l=rev(j)>>(64-n),u=f.unx(l),h=f.x(u+G);
        a[j]=(rev(h)&0xffffffff00000000ull)|B.fail(l,h);
    }
    std::cout<<"left,right,rows,physical,survive,from_left,from_right,from_both\n";
    for(int l=n;l>=0;l--){
        size_t group=U(1)<<(n-l);
        std::array<std::array<int64_t,31>,5> diff{};
        I test=B.ready[l],previous=B.ready[std::max(0,l-1)];
        for(size_t base=0;base<size;base+=group){
            if(group>1)std::merge(b.begin()+base,b.begin()+base+group/2,
                                  b.begin()+base+group/2,b.begin()+base+group,a.begin()+base);
            I last=0;for(size_t j=base;j<base+group;j++){
                U entry=a[j];I h=entry>>32,s=entry;
                int start=(j==base)?0:1+std::countl_zero(last^h);last=h;
                assert(start<=n);
                int k=std::min(n,std::countr_zero(s&test)),p=std::min(n,std::countr_zero(s&previous));
                // All five ranges start at the first new prefix.
                diff[0][start]++;
                auto end=[&](int col,int z){if(z>=start){diff[col][start]++;diff[col][z+1]--;}};
                end(1,k);end(2,p);end(3,std::min(n,k+1));end(4,std::min(n,p+1));
            }
        }
        for(int h=0;h<=n;h++){
            if(h)for(auto& col:diff)col[h]+=col[h-1];
            std::cout<<l<<','<<h<<','<<std::popcount(test&I(mask(h)));
            for(auto &v:diff)std::cout<<','<<v[h];
            std::cout<<'\n';
        }
        a.swap(b);
    }
}

