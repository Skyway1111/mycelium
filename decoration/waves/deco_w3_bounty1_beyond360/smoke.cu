#define SMOKE
#include "join_gpu.cu"
#include <chrono>
template<int B> void test(U seed,U n,U start,int x,int z,bool all=false){
    Params p=params(0,x,z);p=params(forward(seed,p),x,z);
    printf("case %d %d %d %llu %llu %llu\n",all?70:B,x,z,(unsigned long long)p.dec,(unsigned long long)start,(unsigned long long)n);
    Runner run{p,nullptr,nullptr,nullptr,all};CK(cudaMalloc(&run.out,sizeof(Out)));
    scan<B>(run,start,n);CK(cudaFree(run.out));
}
int main(int argc,char**)try{
    using clock=std::chrono::steady_clock;auto start=clock::now();
    cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));CK(cudaEventRecord(a));
    Params p=params(5504131388542975368ull,5,7);
    if(argc>1){
        test<7>(1000,U(1)<<28,0,5,7,true);
        using T=Tile<7>;
        U base=1234567,midMask=mask(T::J-30);
        base|=(midMask-(((base+G)>>30)&midMask))<<30;
        U w=(base|(U(127)<<T::J))^X;
        test<7>(w,U(1)<<14,T::rank(w,p)&~mask(14),5,7,true);
    } else {
    test<7>(1000,U(1)<<28,0,5,7);
    U other=0x8fc792aeb14379a8ull;
    test<8>(other,(U(1)<<28),Tile<8>::rank(other,p)&~mask(28),5,7);
    test<5>(~U(0),1u<<21,Tile<5>::rank(~U(0),p)&~mask(21),5,7);
    test<6>(other,65599,Tile<6>::rank(other,p)-3217,5,7);
    constexpr U high=13679534927396209640ull;
    test<7>(1000,1<<18,0,1048576,0);
    test<7>(1000,1<<18,(high>>25)&~mask(18),1048576,0);
    Params axisP=params(16186132680385132088ull,1,0);
    printf("join %llu 0 256\n",(unsigned long long)axisP.dec);axis::launch(axisP.dec,0,256);
    }
    CK(cudaEventRecord(b));CK(cudaEventSynchronize(b));float ms;CK(cudaEventElapsedTime(&ms,a,b));
    printf("smoke_stream_elapsed_ms %.3f wall_ms %.3f\n",ms,std::chrono::duration<double,std::milli>(clock::now()-start).count());
}catch(std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
