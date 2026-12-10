#include "common.hpp"
#include "lanes.hpp"
std::array<U,33> half(U fixed,U other,U off,int shared){
    int r=64-shared;assert(3<=r && r<=32);
    std::array<int64_t,34> diff{};U anchor=fixed&mask(shared),hi=fixed>>shared;
    int probe=r/2;
    for(U i=0;i<(U(1)<<r);i+=8){
        auto w=eight_full_words(i,anchor,shared),y=across64(w,off);
        auto xor_y=_mm512_xor_si512(y,_mm512_set1_epi64(other));
        unsigned match=_mm512_testn_epi64_mask(xor_y,_mm512_set1_epi64(mask(probe)));
        // Any other member of a midpoint fiber must match either these 'probe'
        // opposite bits or at least r-probe aligned high-completion bits.
        if(((i^hi)&(mask(r-probe)&~U(7)))==0)match=255;
        if(match){
            alignas(64) U v[8];_mm512_store_si512(v,xor_y);
            while(match){
                int lane=std::countr_zero(match);match&=match-1;
                int limit=std::min(r,std::countr_zero((i+lane)^hi));
                int begin=std::max(0,r-std::countr_zero(v[lane]));
                if(limit>=begin){diff[begin]++;diff[limit+1]--;}
            }
        }
    }
    std::array<U,33> result{};int64_t cur=0;
    for(int i=0;i<=r;i++){cur+=diff[i];assert(cur>=1);result[i]=cur;}
    return result;
}
int main(int argc,char**argv){
    assert(argc>=3);int runs=std::stoi(argv[1]),shared=std::stoi(argv[2]),r=64-shared;Mix f(64);
    std::ifstream random("/dev/urandom",std::ios::binary);
    std::cout<<"seed,left,right,fiber\n";
    for(int j=0;j<runs;j++){
        U u;if(argc>3){std::cin>>u;assert(std::cin);}
        else{random.read((char*)&u,8);assert(random);}
        U l=f.w(u),h=f.w(u+G);
        for(bool swap:{false,true}){
            U own=swap?h:l,other=swap?l:h,off=swap?-G:G;
            auto counts=half(own,other,off,shared);
            if(r<=16)for(int d=0;d<=r;d++){
                U num=0;
                for(U z=0;z<(U(1)<<(r-d));z++){
                    U w=(own&mask(shared+d))|(z<<(shared+d==64?0:shared+d));
                    num+=((f.w(f.unw(w)+off)^other)&mask(r-d))==0;
                }
                assert(num==counts[d]);
            }
            for(int d=0;d<=r;d++){
                if(swap && shared==32 && !d)continue;
                int a=shared+d,b=r-d;
                std::cout<<u<<','<<(swap?b:a)<<','<<(swap?a:b)<<','<<counts[d]<<'\n';
            }
        }
        std::cout.flush();
    }
}
