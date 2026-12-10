#include "common.hpp"
int main(int argc,char**argv){
    assert(argc==3);Mix f(64);U anchor=std::stoull(argv[1]),selector=std::stoull(argv[2]);
    std::cout<<"w,h,delta\n";
    for(U hi=0;hi<(U(1)<<32);hi++){
        U w=(hi<<32)|anchor,u=f.unw(w),h=f.w(u+G);
        if((I(h)&0xffffc000u)==selector)std::cout<<w<<','<<h<<','<<(f.middle(u+G)-f.middle(u))<<'\n';
    }
}

