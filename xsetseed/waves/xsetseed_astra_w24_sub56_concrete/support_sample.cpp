#define main archived_native
#include "../xsetseed_astra_w23_concrete_and_stride/native.cpp"
#undef main
#include <omp.h>
#include <random>
int main(int argc,char**argv){
    if(argc!=2&&argc!=3)return 2;bool mt=argc==3;int bits=std::stoi(argv[1]);if(bits<10||bits>40)return 2;
    std::string dir="../xsetseed_astra_w23_concrete_and_stride/";
    for(int k=7;k<=10;k++){
        Index index(k,18,dir+"palette.txt");
        index.physical=std::make_unique<Displacements>(dir+"displacement.bin");
        U sum=0,all=1ull<<bits;
        #pragma omp parallel for reduction(+:sum) schedule(static)
        for(U batch=0;batch<all/1024;batch++){
            U hseed=(batch*G)^0x167fc2dda51bd374ull,lseed=(batch*0x3c79ac492ba7b653ull)^0xfa02bc7364571e8dull;
            std::mt19937_64 engine(mt?batch*0x3243f6a8885a308dull+0x195ef7932be76ca1ull:0);Stats stats;
            for(int i=0;i<1024;i++){
                auto h=index.record(mt?engine():randword(hseed)),l=index.record(mt?engine():randword(lseed));
                U v=h.base-l.base-G;
                if((index.allow[l.base&index.visible]>>(h.base&index.visible))&1)sum+=index.support(h,l,v,stats);
            }
        }
        std::cout<<k<<','<<all<<','<<sum<<'\n'<<std::flush;
    }return 0;
}
