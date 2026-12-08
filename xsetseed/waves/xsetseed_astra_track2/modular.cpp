// Count the modular round-one differential using column transfers on three limbs.
#include <array>
#include <algorithm>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <omp.h>
#include <unordered_map>
#include <vector>
using U=uint64_t;
using Wide=unsigned __int128;
constexpr U G=0x9E3779B97F4A7C15ULL;
U mask(int bits){return bits==64?~U(0):(U(1)<<bits)-1;}
struct Matrix {
    std::array<U,256> x{};
    bool operator==(const Matrix&)const=default;
};
struct Hash {
    size_t operator()(const Matrix& m) const {
        U h=0x92db6f5b293f7b99ULL;
        for(U v:m.x) h=(h^v)*0x9e3779b97f4a7c15ULL;
        return h;
    }
};
struct Multiplicity{U ways=0, digits=0;};
using Classes=std::unordered_map<Matrix,Multiplicity,Hash>;
using Table=std::array<std::array<std::vector<int>,16>,2>;
int state(int gl,int gm,int dl,int dm){return gl+2*gm+4*dl+8*dm;}
Table transitions(int j,int a,U high){
    Table t;
    int g0=(G>>j)&1, g1=(G>>(a+j))&1, d1=(high>>j)&1;
    for(int s=0;s<16;s++)for(int raw=0;raw<4;raw++){
        int l=raw&1,m=raw>>1;
        int h0=l+g0+(s&1),h1=m+g1+(s>>1&1);
        int v0=l^m,v1=m,vh0=(h0^h1)&1,vh1=h1&1;
        int d0=vh0^v0^(s>>2&1);
        int z0=v0+d0+(s>>2&1),z1=v1+d1+(s>>3&1);
        if((z1&1)!=vh1)continue;
        t[d0][s].push_back(state(h0>>1,h1>>1,z0>>1,z1>>1));
    }
    return t;
}
Classes initial(int a,int r,U high){
    int m=mask(r);
    std::vector<Matrix> base(m+1);
    for(int end=0;end<16;end++)for(int l=0;l<=m;l++)for(int v=0;v<=m;v++)for(int t=0;t<=m;t++){
        // Final low/middle carries become the incoming middle/top carries.
        int h0=l+(G&m), h1=v+((G>>a)&m)+(end&1), h2=t+((G>>(2*a))&m)+(end>>1&1);
        int z0=l^v,z1=v^t;
        int vh0=(h0^h1)&m,vh1=(h1^h2)&m;
        int d0=(vh0-z0)&m;
        int q0=z0+d0,q1=z1+(high&m)+(end>>2&1),q2=t+((high>>a)&m)+(end>>3&1);
        if((q1&m)!=vh1 || (q2&m)!=(h2&m))continue;
        int start=state(h0>>r,h1>>r,q0>>r,q1>>r);
        base[d0].x[16*end+start]++;
    }
    Classes c;
    for(int digit=0;digit<int(base.size());digit++){auto& item=c[base[digit]];item.ways++;item.digits=digit;}
    c.erase(Matrix{});
    return c;
}
Classes advance(const Classes& current,const Table& t,bool backward,int j){
    Classes out;
    for(auto& [m,ways]:current)for(int digit=0;digit<2;digit++){
        Matrix w;
        for(int end=0;end<16;end++)for(int old=0;old<16;old++)for(int next:t[digit][old]){
            if(backward) w.x[16*end+old]+=m.x[16*end+next];
            else w.x[16*end+next]+=m.x[16*end+old];
        }
        auto& nw=out[w];nw.ways+=ways.ways;nw.digits=ways.digits|(U(digit)<<j);
    }
    out.erase(Matrix{});
    return out;
}
int main(int argc,char** argv){
    int n=argc>1?atoi(argv[1]):20;
    int a=(30*n+32)/64,r=n-2*a,cut=(a+r)/2;
    assert(r>=0 && r<=6 && a>r);
    U g=G&mask(n),bound=mask(n-a)*2;
    // For these widths [g-bound,g+bound] does not wrap. Test numerically.
    assert(g>=bound && mask(n)-g>=bound);
    std::map<U,U> histogram;
    U pmax=0,smax=0,dots=0, support=0, peak=0, mode=0;
    Wide mass=0; long double entropy=0, cp=0;
    std::array<U,65> logbins{};
    bool trace=argc>2;
    #pragma omp parallel for schedule(dynamic) if(n==64)
    for(U h=(g-bound)>>a;h<=((g+bound)>>a);h++){
        Classes p=initial(a,r,h),s;
        Matrix id;for(int i=0;i<16;i++)id.x[17*i]=1;s[id]={1,0};
        for(int j=r;j<cut;j++) p=advance(p,transitions(j,a,h),false,j);
        for(int j=a-1;j>=cut;j--) s=advance(s,transitions(j,a,h),true,j);
        U ls=0,lp=0,lmode=0; Wide lm=0;long double le=0,lc=0;
        std::array<U,65> bins{};
        std::vector<U> sw,ex;
        std::array<std::vector<U>,256> col;
        for(auto& [k,w]:s){
            sw.push_back(w.ways);ex.push_back(w.digits);
            for(int i=0;i<256;i++)col[i].push_back(k.x[i]);
        }
        std::vector<U> freq(s.size());
        for(auto& [m,pw]:p){
            std::fill(freq.begin(),freq.end(),0);
            for(int i=0;i<256;i++)if(m.x[i]){
                U v=m.x[i];auto& x=col[i];
                for(size_t j=0;j<s.size();j++)freq[j]+=v*x[j];
            }
            for(size_t j=0;j<s.size();j++){
                U f=freq[j];if(!f)continue;
                U ways=pw.ways*sw[j];
                if(n<64) histogram[f]+=ways;
                bins[std::bit_width(f)-1]+=ways;
                ls+=ways;lm+=Wide(f)*ways;if(f>lp){lp=f;lmode=(h<<a)|pw.digits|ex[j];}
                double prob=std::ldexp(double(f),-n);
                le+=ways*prob*(n-std::log2(double(f)));
                lc+=ways*prob*prob;
            }
        }
        #pragma omp critical
        {
            pmax=std::max<U>(pmax,p.size());smax=std::max<U>(smax,s.size());
            support+=ls;if(lp>peak){peak=lp;mode=lmode;}mass+=lm;entropy+=le;cp+=lc;
            for(int i=0;i<65;i++)logbins[i]+=bins[i];
            dots+=p.size()*s.size();
            if(trace)std::cerr<<h<<" "<<p.size()<<" "<<s.size()<<" "<<ls<<" "<<support<<" "<<dots<<"\n";
        }
    }

    std::cout<<"{\"n\":"<<n<<",\"hist\":[";
    bool first=true;
    for(auto [freq,outputs]:histogram){

        std::cout<<(first?"":",")<<"["<<freq<<","<<outputs<<"]"; first=false;
    }
    assert(mass==(Wide(1)<<n));
    std::cout.precision(15);
    std::cout<<"],\"support\":"<<support<<",\"entropy\":"<<entropy<<",\"max_prefix_classes\":"<<pmax
             <<",\"max_suffix_classes\":"<<smax<<",\"class_dots\":"<<dots<<",\"mode_D\":"<<mode<<",\"max_frequency\":"<<peak<<",\"collision_probability\":"<<cp<<",\"log_bins\":[";
    for(int i=0;i<=64;i++)std::cout<<(i?",":"")<<logbins[i];std::cout<<"]}\n";
}
