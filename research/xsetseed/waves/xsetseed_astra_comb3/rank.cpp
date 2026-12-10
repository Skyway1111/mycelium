#include <algorithm>
#include <cstdint>
#include <vector>
extern "C" int rank5(const int8_t *src,int rows,int cols,int p){
    std::vector<int> v(rows*cols),inv(p);
    inv[1]=1;
    for(int i=2;i<p;i++)inv[i]=p-int((int64_t(p/i)*inv[p%i])%p);
    for(int i=0;i<rows*cols;i++)v[i]=(p+int(src[i]))%p;
    int r=0;
    for(int j=0;j<cols && r<rows;j++){
        int pivot=r;
        while(pivot<rows && !v[pivot*cols+j])pivot++;
        if(pivot==rows)continue;
        auto a=v.begin()+r*cols;
        if(pivot!=r)std::swap_ranges(a+j,a+cols,v.begin()+pivot*cols+j);
        for(int i=r+1;i<rows;i++){
            auto b=v.begin()+i*cols;
            if(!b[j])continue;
            int q=p-int((int64_t(b[j])*inv[a[j]])%p);
            for(int t=j;t<cols;t++)b[t]=int((int64_t(q)*a[t]+b[t])%p);
        }
        r++;
    }
    return r;
}
