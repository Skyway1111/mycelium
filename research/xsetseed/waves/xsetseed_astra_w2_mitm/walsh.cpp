#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
int main(int argc,char**argv){
    if(argc!=3)return 1;
    int n=std::stoi(argv[1]),N=1<<n;std::ifstream file(argv[2],std::ios::binary);
    std::vector<uint32_t> val(N);file.read((char*)val.data(),N*4);if(!file)return 2;
    std::vector<int> w(N);int best=0,aa=0,bb=0;auto start=std::chrono::steady_clock::now();
    for(int a=1;a<N;a++){
        for(int j=0;j<N;j++)w[j]=1-2*(std::popcount(val[j]&a)&1);
        for(int h=1;h<N;h*=2)for(int i=0;i<N;i+=2*h)for(int j=0;j<h;j++){int l=w[i+j],r=w[i+j+h];w[i+j]=l+r;w[i+j+h]=l-r;}
        for(int j=0;j<N;j++)if(std::abs(w[j])>std::abs(best)){best=w[j];aa=a;bb=j;}
    }
    std::cout<<"{\"n\":"<<n<<",\"alpha\":"<<aa<<",\"input_mask\":"<<bb<<",\"signed_sum\":"<<best<<",\"seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"}\n";
}
