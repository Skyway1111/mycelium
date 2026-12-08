#include "common.hpp"
#include <fstream>
int main(){
    Model f(64);U s=123;auto b=random_matrix(64,s);U u=randword(s),h=f.f(u+G),t=f.f(u)^lin(b.col,h);
    Basis regular{};std::ofstream out("input_dense.txt");
    for(int i=0;i<64;i++){
        U r=0;for(int j=0;j<64;j++)r|=(b.col[j]>>i&1)<<j;
        out<<std::hex<<(1ull<<i)<<" "<<r<<" "<<(t>>i&1)<<"\n";regular[i]={1ull<<i,b.col[i]};
    }
    Split chart(64,5,regular);if(chart.shared)return 2;
    Pivots p;for(int i=0;i<64;i++){U label=1ull<<i;p.insert(chart.axes[i].h,label);}
    U word=h,index=0;if(p.insert(word,index))return 2;
    printf("{\"u\":%llu,\"index\":%llu}\n",u,index);
}
