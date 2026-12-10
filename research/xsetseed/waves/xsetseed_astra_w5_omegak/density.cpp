#include "../xsetseed_astra_w2_invgraph/common.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
using S=__int128_t;
#include <bit>
#include <cstdlib>
#include <numeric>
using Big=__uint128_t;
struct Span { U lo,hi; };
std::string decimal(Big x) {
    std::string v;
    do {v+=char('0'+x%10);x/=10;} while(x);
    return {v.rbegin(),v.rend()};
}
void require(bool b) { if(!b) throw std::runtime_error("count identity failed"); }

struct Interval { S lo,hi; };
struct WindowProjection {
    Model f;
    int k,bits,s2,d;
    U mm,W,inverse,c1,c2;
    std::vector<U> qs;
    WindowProjection(int n,int window,const char* file):f(n),k(window),bits(n-k),
        s2(bits-2*f.b),d(int(mask(k))),mm(mask(bits)),W(2*mask(n-f.a)),inverse(I1) {
        if(const char* word=std::getenv("BITLIFT_K1")) {
            U value=std::stoull(word,nullptr,0);require(value%2);inverse=inv(value);
        }
        c1=inverse<<(bits-f.b);c2=inverse<<s2;
        std::ifstream in(file);
        for(std::string line;std::getline(in,line);) {
            std::istringstream row(line);int width,win;U q;
            if(row>>width>>win && width==n && win==k) while(row>>q)qs.push_back(q);
        }
        require(qs.size()>=3);
    }
    S lift(U v) const {v&=mm;return v>mm/2?S(v)-mm-1:S(v);}
    std::vector<Interval> intervals(int gamma) const {
        std::vector<Interval> out;
        for(size_t i=0;i<qs.size();i++) {
            U q=qs[i];S e1=lift(q*c1),e2=lift(q*c2);
            S start=gamma*e2,width=0;
            for(int r=0;r<k;r++) {
                bool minus=(gamma>>r)&1;
                S edge=i<3?(e1+(minus?-e2:e2))*(S(1)<<r):lift((q*(minus?c1-c2:c1+c2))<<r);
                start+=std::min(S(0),edge);width+=edge<0?-edge:edge;
            }
            out.push_back({start,start+width});
        }
        return out;
    }
};

// The top cleared chunk is uniform. Store one period of the other two differences.
struct Mass {
    int shift, bin_shift;
    U length, period, total;
    struct Entry { U residue, mass; };
    std::vector<Entry> points;
    std::vector<unsigned> bins;
    explicit Mass(const WindowProjection& a):shift(a.f.n-a.f.b),bin_shift(std::max(0,shift-22)),
        length(U(1)<<(a.f.b-a.k)),period(U(1)<<shift) {
        int f=1<<a.s2, h=int(length);
        U step=U(1)<<(a.f.n-2*a.f.b);
        points.reserve(size_t(2*f-1)*(2*h-1)+1);
        for(int i=1-f;i<f;i++) for(int j=1-h;j<h;j++) {
            U v=(a.inverse*(U(i)+step*U(j))-G)&(period-1);
            points.push_back({v,U(f-std::abs(i))*(h-std::abs(j))});
        }
        std::sort(points.begin(),points.end(),[](auto x,auto y){return x.residue<y.residue;});
        total=0;
        for(auto& p:points) {auto w=p.mass;p.mass=total;total+=w;}
        require(total==U(f)*f*length*length);
        points.push_back({period,total});
        bins.resize((period>>bin_shift)+1);
        unsigned at=0;
        for(U i=0;i<bins.size();i++) {
            while(points[at].residue<(i<<bin_shift)) at++;
            bins[i]=at;
        }
    }
    Big below(U stop) const {
        U x=stop&(period-1), bin=x>>bin_shift;
        auto i=bins[bin],end=bins[bin+1];
        while(i<end) {unsigned mid=(i+end)/2;if(points[mid].residue<x)i=mid+1;else end=mid;}
        return Big(stop>>shift)*total+points[i].mass;
    }
};

struct Axis { U q,lo,width; };
std::vector<Span> intersect(const std::vector<Span>& input,Axis axis,U m,int bits) {
    std::vector<Span> result;
    S q=axis.q, lo=axis.lo, hi=lo+axis.width;
    for(auto [l,r]:input) {
        S first=(q*l-hi+m-1)>>bits,last=(q*r-lo)>>bits;
        for(S j=first;j<=last;j++) {
            S a=lo+j*m,b=hi+j*m;
            U left=a<=q*l?l:U((a+q-1)/q);
            U right=b>=q*r?r:U(b/q);
            if(left<=right) result.push_back({left,right});
        }
    }
    return result;
}

int main(int argc,char** argv) try {
    if(argc<4) throw std::runtime_error("density n k palettes [start_profile end_profile]");
    int n=std::stoi(argv[1]),k=std::stoi(argv[2]);
    require(n>=12 && n<=64 && k>=1 && k<=10 && k<=n-2*((27*n+32)/64) && k<(27*n+32)/64);
    WindowProjection a(n,k,argv[3]);
    U m=a.mm+1;
    Mass mass(a);
    std::vector<std::vector<Interval>> anchors;
    for(int g=0;g<=a.d;g++) anchors.push_back(a.intervals(g));
    int profiles=1;
    for(int i=0;i<k;i++) profiles*=3;
    int start=argc>4?std::stoi(argv[4]):0,end=argc>5?std::stoi(argv[5]):profiles;
    require(start>=0 && start<end && end<=profiles);
    Big residues[2]{},weights[2]{};
    U masks=0;
    for(int profile=start;profile<end;profile++) {
        int gh=0,gl=0,t=profile;
        for(int r=0;r<k;r++,t/=3) {if(t%3>0) gh|=1<<r;if(t%3==2) gl|=1<<r;}
        U ways=U(1)<<std::popcount(unsigned(gh^gl));
        masks+=ways;
        std::vector<Span> spans{{0,m-1}};
        for(int stage=0;stage<2;stage++) {
            std::vector<Axis> axes;
            for(size_t i=stage?3:0;i<(stage?a.qs.size():3);i++) {
                U q=a.qs[i];
                auto h=anchors[gh][i],l=anchors[gl][i];
                S lo=l.lo-h.hi-S(q)*a.W, width=l.hi-h.lo+S(q)*a.W-lo;
                if(width<S(m-1) && q) axes.push_back({q,U(lo)&a.mm,U(width)});
            }
            std::sort(axes.begin(),axes.end(),[](auto x,auto y){return x.q<y.q;});
            for(auto axis:axes) spans=intersect(spans,axis,m,a.bits);
            Big card=0,weighted=0;
            for(auto [lo,hi]:spans) {card+=hi-lo+1;weighted+=mass.below(hi+1)-mass.below(lo);}
            residues[stage]+=ways*card;weights[stage]+=ways*weighted;
            if(n<=17) {
                Big vr=0,vw=0;
                for(int hmask=0;hmask<=a.d;hmask++) {
                    int lmask=hmask^(gh^gl);
                    if((hmask&lmask)!=gl) continue;
                    for(U v=0;v<m;v++) {
                        bool ok=true;
                        for(size_t i=0;i<(stage?a.qs.size():3);i++) {
                            auto h=anchors[hmask][i],l=anchors[lmask][i];
                            S x=S(v*a.qs[i]&a.mm)+h.lo-l.hi-S(a.qs[i])*a.W;
                            S width=h.hi-h.lo+l.hi-l.lo+2*S(a.qs[i])*a.W;
                            if(S(U(-x)&a.mm)>width){ok=false;break;}
                        }
                        if(ok){vr++;vw+=mass.below(v+1)-mass.below(v);}
                    }
                }
                require(vr==ways*card && vw==ways*weighted);
            }
        }
    }
    std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"start\":"<<start<<",\"end\":"<<end
      <<",\"profiles\":"<<profiles<<",\"directions\":"<<a.qs.size()
      <<",\"residue_den\":"<<decimal(Big(m)*masks)<<",\"target_den\":"<<decimal(mass.below(m)*masks)
      <<",\"residue_3\":"<<decimal(residues[0])<<",\"residue_all\":"<<decimal(residues[1])
      <<",\"target_3\":"<<decimal(weights[0])<<",\"target_all\":"<<decimal(weights[1])<<"}\n";
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
