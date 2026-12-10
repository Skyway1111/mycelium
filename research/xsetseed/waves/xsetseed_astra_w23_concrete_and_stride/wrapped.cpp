// Wave 5's coherent and wrapped interval construction, with native target and stride masses.
#define main previous_wrap_counter
#include "../xsetseed_astra_w5_omegak/density.cpp"
#undef main
#include <map>
#include <memory>
struct Entry23 {U r, all, keep;};
struct PairMass {Big all=0,keep=0;};
struct Distribution {
    std::vector<Entry23> pt;
    std::vector<unsigned> bins;
    U period=0,all=0,keep=0,fold;
    unsigned binShift=0;
    Distribution(int k,U q):fold(q&-q){
        period=(1ull<<37)*fold;int f=1<<std::max(0,10-k),H=1<<(27-k);U step=1ull<<10;
        binShift=std::max(0,int(std::countr_zero(period))-20);
        std::vector<bool> edge(f*f);
        for(int x=0;x<f;x++)for(int y=0;y<f;y++)for(int carry=0;carry<2;carry++)
            edge[(x^y)*f+(((x+G)^(y+(G>>30)+carry))&(f-1))]=1;
        std::vector<unsigned> ok(2*f-1);
        for(int u=0;u<f;u++)for(int v=0;v<f;v++)ok[f-1+v-u]+=edge[(I1*u&(f-1))*f+(I1*v&(f-1))];
        pt.reserve(size_t(2*f-1)*(2*H-1)+1);
        for(int i=1-f;i<f;i++)for(int j=1-H;j<H;j++){
            U r=q*(I1*(U(i)+step*U(j))-G)&(period-1),w=H-std::abs(j);
            pt.push_back({r,w*(f-std::abs(i)),w*ok[i+f-1]});
        }
        std::sort(pt.begin(),pt.end(),[](auto a,auto b){return a.r<b.r;});
        for(auto &v:pt){U x=v.all,y=v.keep;v.all=all;v.keep=keep;all+=x;keep+=y;}
        pt.push_back({period,all,keep});bins.resize((period>>binShift)+1);
        unsigned j=0;for(U b=0;b<bins.size();b++){while(pt[j].r<(b<<binShift))j++;bins[b]=j;}
        require(all==U(f)*f*H*H);
    }
    PairMass below(U t)const{
        U v=t&(period-1),g=v>>binShift;unsigned i=bins[g],j=bins[g+1];
        while(i<j){auto mid=i+(j-i)/2;if(pt[mid].r<v)i=mid+1;else j=mid;}
        return {(Big(t/period)*all+pt[i].all)*fold,(Big(t/period)*keep+pt[i].keep)*fold};
    }
    PairMass span(U lo,U hi)const{auto a=below(lo),b=below(hi+1);return {b.all-a.all,b.keep-a.keep};}
};
int main(int argc,char**argv)try{
    if(argc<3)throw std::runtime_error("wrapped k palette [first past]");int k=std::stoi(argv[1]);require(k>=6&&k<=10);WindowProjection a(64,k,argv[2]);U m=a.mm+1;
    int end=1;for(int j=0;j<k;j++)end*=3;int first=argc>3?std::stoi(argv[3]):0,past=argc>4?std::stoi(argv[4]):end;
    require(0<=first&&first<past&&past<=end);std::map<U,std::unique_ptr<Distribution>> mass;
    auto get=[&](U q)->Distribution& {auto &v=mass[q];if(!v)v=std::make_unique<Distribution>(k,q);return *v;};
    auto &base=get(1);auto total=base.below(m);std::vector<std::vector<Interval>> intervals;
    for(int g=0;g<=a.d;g++)intervals.push_back(a.intervals(g));
    U masks=0,work[3]={};PairMass aggregate[2];
    for(int z=first;z<past;z++){
        int h=0,l=0,t=z;for(int j=0;j<k;j++,t/=3){if(t%3>=1)h|=1<<j;if(t%3==2)l|=1<<j;}
        U ways=1ull<<std::popcount(unsigned(h^l));masks+=ways;std::vector<Axis>A;PairMass last{};
        for(int stage=0;stage<2;stage++){
            auto initial=A.size();for(unsigned j=stage?3:0;j<(stage?a.qs.size():3);j++){
                auto x=intervals[h][j],y=intervals[l][j];U q=a.qs[j];S lo=y.lo-x.hi-S(q)*a.W,w=y.hi-x.lo+S(q)*a.W-lo;
                if(w<S(m-1))A.push_back({q,U(lo)&a.mm,U(w)});
            }
            PairMass value;
            if(stage&&initial==A.size())value=last;
            else if(A.empty()){value=total;work[0]++;}
            else if(A.size()==1&&k>=9&&!std::getenv("WRAP_LITERAL")){
                auto axis=A[0];auto &dist=get(axis.q);auto l=dist.below(axis.lo),h=dist.below(axis.lo+axis.width+1);
                value={h.all-l.all,h.keep-l.keep};work[1]++;
            }else{
                auto sorted=A;std::sort(sorted.begin(),sorted.end(),[](auto x,auto y){return x.q<y.q;});
                std::vector<Span> spans{{0,m-1}};for(auto axis:sorted)spans=intersect(spans,axis,m,a.bits);
                for(auto [lo,hi]:spans){auto v=base.span(lo,hi);value.all+=v.all;value.keep+=v.keep;}work[2]++;
            }
            aggregate[stage].all+=value.all*ways;aggregate[stage].keep+=value.keep*ways;last=value;
        }
    }
    std::cout<<k<<','<<first<<','<<past<<','<<masks<<','<<decimal(total.all*masks)<<','<<decimal(aggregate[0].all)<<','<<decimal(aggregate[0].keep)<<','<<decimal(aggregate[1].all)<<','<<decimal(aggregate[1].keep)<<','<<work[0]<<','<<work[1]<<','<<work[2]<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
