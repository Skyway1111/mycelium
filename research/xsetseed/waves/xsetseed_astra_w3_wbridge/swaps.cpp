#include "mix.hpp"
#include "lanes.hpp"
#include <map>
constexpr U S=0xffc0003ff80007ffull;
struct Cell{U any=0,all=~U(0);bool used=false;void add(U v){used=true;any|=v;all&=v;}};
int main(int argc,char**argv){
    int reps=argc>1?std::stoi(argv[1]):1;
    int begin=argc>2?std::stoi(argv[2]):0,end=argc>3?std::stoi(argv[3]):34;
    std::mt19937_64 rng(argc>4?std::stoull(argv[4]):904556);const int keep=16;
    std::vector<int> bits;for(int i=0;i<64;i++)if(S>>i&1)bits.push_back(i);
    std::cout<<"rep,side,kind,remove,add,fraction,reference\n";
    for(int rep=0;rep<reps;rep++)for(int side=0;side<2;side++)for(int run=begin;run<end;run++){
        bool cross=run>=2;
        U left=cross?S^(U(1)<<bits[run-2]):S;
        U var=_pdep_u64(mask(keep)<<(keep*(run&1)),S),tagmask=S^var,tag=rng()&tagmask;
        U fixed=rng()&left,fill=~left,N=U(1)<<(64-std::popcount(left));
        alignas(64) U spread[256];for(U i=0;i<256;i++)spread[i]=_pdep_u64(i,fill);
        std::vector<Cell> cell(1<<keep);std::vector<unsigned char> halves(1<<keep);U vtag=U(1)<<bits[cross?run-2:0];
        for(U i=0;i<N;i+=256){
            U lo=fixed|_pdep_u64(i,fill);auto a=_mm512_set1_epi64(lo);
            for(int j=0;j<256;j+=8){
                auto x=_mm512_or_si512(a,_mm512_load_si512(spread+j)), y=across64(x,side?-G:G);
                auto ok=_mm512_cmpeq_epi64_mask(_mm512_and_si512(y,_mm512_set1_epi64(tagmask)),_mm512_set1_epi64(tag));
                if(ok){alignas(64) U val[8];_mm512_store_si512(val,y);
                    while(ok){int t=std::countr_zero(ok);ok&=ok-1;U z=_pext_u64(val[t],var);
                        cell[z].add(val[t]);halves[z]|=1u<<bool((lo|spread[j+t])&vtag);}
                }
            }
        }
        U ref=0;for(unsigned i=0;i<cell.size();i++)ref+=cross?std::popcount(halves[i]):cell[i].used;
        for(int rm:bits){
            U sel=U(1)<<rm;if(cross?sel!=vtag:!(var&sel))continue;
            U cnt[64]{},base=0,pos=_pext_u64(sel,var);
            for(U i=0;i<cell.size();i++){
                if(!cross&&(i&pos))continue;
                Cell c=cell[i];if(!cross){Cell &z=cell[i|pos];c.used|=z.used;c.any|=z.any;c.all&=z.all;}
                if(!c.used)continue;
                base++;U diff=(c.any^c.all)&~S;
                while(diff){int t=std::countr_zero(diff);diff&=diff-1;cnt[t]++;}
            }
            double den=U(1)<<(keep+int(cross));
            for(int t=0;t<64;t++)if(!(S>>t&1))std::cout<<rep<<','<<side<<','<<(cross?"cross":"same")<<','<<rm<<','<<t<<','<<(base+cnt[t])/den<<','<<ref/den<<'\n';
        }
        std::cout.flush();
    }
}
