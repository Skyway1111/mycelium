#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
using U=uint64_t;
U mix(U u){
    U y=(u^(u>>30))*0xBF58476D1CE4E5B9ULL;
    return (y^(y>>27))*0x94D049BB133111EBULL;
}
int main(int argc,char**argv){
    U n=U(1)<<std::atoi(argv[1]),beta=std::strtoull(argv[2],nullptr,0),count=0;
    auto begin=std::chrono::steady_clock::now();
    for(U u=0;u<n;u++)count+=(mix(u)^mix(u+0x9E3779B97F4A7C15ULL))==beta;
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    std::cout<<"{\"count\":"<<n<<",\"beta\":"<<beta<<",\"hits\":"<<count<<",\"seconds\":"<<seconds<<"}\n";
}
