#include "build/distribution.hpp"
#include <atomic>
#include <chrono>
#include <omp.h>
#include <mutex>
#include <array>

struct DeltaMass {
    __int128 all=0, stride=0;
    void add(PairMass v,U n){all+=(__int128)v.all*n;stride+=(__int128)v.keep*n;}
};
int main(int argc,char** argv) try {
    if(argc<2) return 2;
    int k=std::stoi(argv[1]);
    WindowProjection a(64,k,"palettes.txt");
    int profiles=1;
    for(int j=0;j<k;j++)profiles*=3;
    int first=argc>2?std::stoi(argv[2]):0, past=argc>3?std::stoi(argv[3]):profiles;
    require(first>=0&&first<past&&past<=profiles);
    U m=a.mm+1;
    const S neg=std::getenv("W24_SYMMETRIC")?S(a.W):S(23610424336ll);
    const S pos=std::getenv("W24_SYMMETRIC")?S(a.W):S(25781699552ll);
    const int old[]={17,19,20,20};
    const std::array<int,5> sizes{old[k-7],64,128,256,512};
    std::vector<std::vector<Interval>> env;
    for(int i=0;i<=a.d;i++)env.push_back(a.intervals(i));
    std::array<int,5> active{};
    for(int idx=0;idx<512;idx++){
        S smallest=m*20;
        for(auto&row:env)smallest=std::min(smallest,row[idx].hi-row[idx].lo);
        if(2*smallest+S(a.qs[idx])*(neg+pos) < m-1)
            for(int j=0;j<5;j++)active[j]+=idx<sizes[j];
    }
    auto begin=std::chrono::steady_clock::now();
    std::map<U,std::unique_ptr<Distribution>> single;
    Distribution base(k,1);
    std::mutex lock;
    const auto singles=[&](U q)->const Distribution&{
        std::scoped_lock g(lock);
        auto& p=single[q];if(!p)p=std::make_unique<Distribution>(k,q);
        return *p;
    };
    PairMass total=base.below(m);
    std::array<DeltaMass,5> sums{};
    U waysum=0;
    #pragma omp parallel
    {
        std::array<DeltaMass,5> local{};
        U nw=0;
        #pragma omp for schedule(dynamic,4)
        for(int z=first;z<past;z++){
            int h=0,l=0,t=z;
            for(int j=0;j<k;j++,t/=3){
                h|=(t%3>=1)<<j;l|=(t%3==2)<<j;
            }
            U ways=1ull<<std::popcount(unsigned(h^l));nw+=ways;
            std::vector<Axis> axes;
            std::vector<Span> spans;
            PairMass v=total;
            int applied=0;
            for(int j=0;j<5;j++){
                const int last=j?sizes[j-1]:0;
                size_t before=axes.size();
                for(int i=last;i<sizes[j];i++){
                    auto x=env[h][i],y=env[l][i];U q=a.qs[i];
                    S lo=y.lo-x.hi-S(q)*neg;
                    S width=y.hi-x.lo+S(q)*pos-lo;
                    if(width<m-1)axes.push_back({q,U(lo)&(m-1),U(width)});
                }
                if(axes.size()!=before){
                    if(axes.size()==1&&k>=9){
                        auto axis=axes[0];auto& d=singles(axis.q);
                        auto b=d.below(axis.lo),e=d.below(axis.lo+axis.width+1);
                        v={e.all-b.all,e.keep-b.keep};
                    }else{
                        if(!applied)spans={{0,m-1}};
                        std::sort(axes.begin()+applied,axes.end(),[](auto x,auto y){return x.q<y.q;});
                        for(size_t i=applied;i<axes.size();i++)spans=intersect(spans,axes[i],m,a.bits);
                        applied=axes.size();v={};
                        for(auto s:spans){auto tmp=base.span(s.lo,s.hi);v.all+=tmp.all;v.keep+=tmp.keep;}
                    }
                }
                local[j].add(v,ways);
            }
        }
        std::scoped_lock g(lock);
        waysum+=nw;
        for(int j=0;j<5;j++){sums[j].all+=local[j].all;sums[j].stride+=local[j].stride;}
    }
    for(int j=0;j<5;j++){
        std::cout<<k<<','<<first<<','<<past<<','<<sizes[j]<<','<<active[j]<<','<<decimal(total.all*waysum)<<','<<decimal(sums[j].all)<<','<<decimal(sums[j].stride)<<'\n';
    }
    std::cerr<<k<<' '<<past-first<<" profiles "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()<<" s\n";
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
