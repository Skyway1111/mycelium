#define FUSED_LIBRARY
#include "fused_hunter.cu"
#include "../deco_w4_mega_diamond_vein/simulator.hpp"
#include <set>
struct Record{Pos p[9];U a,b;};
__global__ void replayOrigins(Record*out,unsigned n){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    U seed=i?U(i)*0xe3779b97f4a7c150ULL+10:U(-6891848762888992262LL);
    Raw s(seed+salt(18)),m(seed+salt(19));SolidBlob prior[8];
    for(int j=0;j<7;j++){Pos p=position(s,18);out[i].p[j]=p;advanceSolid(s,p,4,prior,j);}
    auto p=position(m,19);out[i].p[7]=p;advanceSolid(m,p,8,prior,7);
    out[i].p[8]=position(m,19);out[i].a=m.a;out[i].b=m.b;
}
struct Substrate{
    static constexpr bool audit=false;
    std::set<std::array<int,3>> written;
    bool geometry(){return true;}
    bool admit(Pos){return true;}
    bool fossilAllowed(){return false;}
    void bone(Pos){}
    std::pair<bool,bool> substrate(Pos p){return {!written.count({p.x,p.y,p.z}),false};}
    void write(Pos p,int){written.insert({p.x,p.y,p.z});}
};
int main(){
    constexpr unsigned n=8192;std::vector<Record> rows(n);
    {GpuLock gpu;Array<Record> out(n);replayOrigins<<<(n+127)/128,128>>>(out.ptr,n);
     check(cudaMemcpy(rows.data(),out.ptr,n*sizeof(Record),cudaMemcpyDeviceToHost));}
    for(unsigned i=0;i<n;i++){
        U d=i?U(i)*0xe3779b97f4a7c150ULL+10:U(-6891848762888992262LL);Substrate env;
        Raw s(d+salt(18)),m(d+salt(19));
        for(int j=0;j<9;j++){int id=j<7?18:19;auto&r=j<7?s:m;auto p=position(r,id);
            if(!(p==rows[i].p[j])){fprintf(stderr,"origin mismatch %u %d\n",i,j);return 1;}
            if(j<8)ore(env,r,p,id);
        }
        if(m.a!=rows[i].a || m.b!=rows[i].b)return 1;
    }
    printf("Matched %u independent solid seeds, %u GPU/CPU origin coordinates and all final medium RNG states.\n",n,9*n);
}
