#define main archived_feature_driver
#include "features.cpp"
#undef main
#include <fstream>
#include <random>
#include <sstream>
#include <cmath>
struct Filter {
    int k,e,D,budget;Shape n,span;long double prob;
    std::array<Axis,3> axes;
    Shape keys(U base,unsigned own,unsigned other,bool right)const{
        unsigned s=other&((1u<<(e-1))-1);int p=64-k;
        U x=base^(U(s)<<p),z=x*I2,y=z^(z>>27)^(z>>54),top=~0ull<<p;
        unsigned value=(I1*(y&~(top|(top>>27)|(top>>54))))>>(32+e-k);
        Shape key{};
        for(int j=0;j<3;j++){
            auto a=axes[j];unsigned ca=unsigned(a.q*I1);
            unsigned correction=ca*unsigned(y>>p)+a.b*unsigned(y>>(p-27))+a.c*unsigned(y>>(p-54));
            if((ca^a.b^a.c)&1)correction^=own&(1u<<(e-1));
            unsigned t=a.q*value+(correction<<(32-e))+(right?a.r-a.off:0);
            key[j]=(U(t)*n[j])>>32;
        }return key;
    }
    bool passes(Shape l,Shape h)const{
        for(int f=0;f<3;f++)if((h[f]-l[f]+n[f])%n[f]>span[f])return false;
        return true;
    }
    void encode(U base,unsigned own,bool right,std::array<U,8>& bits)const{
        int levels=1<<(e-1),block=n[0]+n[1]+n[2];unsigned label=own&(levels-1);
        for(int s=0;s<levels;s++){
            auto key=keys(base,own,s,right);int start=(right?(s*levels+label):(label*levels+s))*block;
            for(int f=0;f<3;f++){for(int v=0;v<=(right?span[f]:0);v++){
                    int pos=start+(key[f]-v+n[f])%n[f];bits[pos/64]|=1ull<<(pos&63);
                }start+=n[f];}
        }
    }
};
int main(){
    std::ifstream input("features.csv");std::string line;std::getline(input,line);
    std::array<std::array<Filter,2>,4> winners{};
    while(std::getline(input,line)){
        std::replace(line.begin(),line.end(),',',' ');std::istringstream row(line);
        Filter f;int tune;long double den,num;row>>f.k>>f.e>>f.D>>tune;
        for(auto& v:f.n)row>>v;for(auto& v:f.span)row>>v;row>>den>>num;
        f.prob=num/den;f.axes=makeAxes(f.k,f.e);
        auto& current=winners[f.k-7][f.D==512];if(!current.D||f.prob<current.prob)current=f;
    }
    Model model(64);
    std::cout<<"k,D,lift,random_pairs,random_passes,physical_pairs,full_bitvector_pairs\n";
    for(auto& cut:winners)for(auto f:cut){
        std::mt19937_64 rng(0x20241208u+f.k);U passes=0,N=1<<19,planted=1<<15;int p=64-f.k;
        for(U t=0;t<N+planted;t++){
            U l=rng(),h=rng();if(t>=N){U u=rng();l=model.f(u);h=model.f(u+G);}
            unsigned pc=rng()&mask(f.k),qc=rng()&mask(f.k);
            U baseL=l^(U(qc)<<p),baseH=h^(U(pc)<<p);
            auto L=f.keys(baseL,pc,qc,false),H=f.keys(baseH,qc,pc,true);
            bool ok=f.passes(L,H);
            if(ok!=f.passes(f.keys(l,0,0,false),f.keys(h,0,0,true)))throw std::runtime_error("selector rotation");
            if(t<1024||t-N<1024){
                std::array<U,8> a{},b{};f.encode(baseL,pc,false,a);f.encode(baseH,qc,true,b);
                unsigned ab=0,xx=0,pa=0,pb=0;for(int i=0;i<f.D/64;i++){
                    ab+=std::popcount(a[i]&b[i]);xx+=std::popcount(a[i]^b[i]);pa+=std::popcount(a[i]);pb+=std::popcount(b[i]);}
                if(ok!=(ab==3)||ok!=(xx+6==pa+pb))throw std::runtime_error("unary dot");
            }
            if(t>=N&&!ok)throw std::runtime_error("physical miss");if(t<N)passes+=ok;
        }
        long double sd=std::sqrt(N*f.prob*(1-f.prob));
        if(std::abs(passes-N*f.prob)>8*sd+5)throw std::runtime_error("frequency mismatch");
        std::cout<<f.k<<','<<f.D<<','<<f.e<<','<<N<<','<<passes<<','<<planted<<",2048\n";
    }return 0;
}
