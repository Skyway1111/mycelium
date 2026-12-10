#include "audit_core.hpp"
using Wide = __uint128_t;

std::string decimal(Wide x) {
    std::string s;
    do {s+=char('0'+x%10);x/=10;} while (x);
    return {s.rbegin(),s.rend()};
}

struct Middle {
    const U bmask, length;
    static constexpr int block_bits=8;
    std::vector<U> prefix;
    Middle(int b,int k):bmask(mask(b)),length(1ull<<(b-k)) {
        U last=0;
        for (U i=0;i<=bmask;++i) {
            if ((i&mask(block_bits))==0) prefix.push_back(last);
            last+=weight(i);
        }
        prefix.push_back(last);
        if (last!=length*length) throw std::runtime_error("middle difference mass");
    }
    U weight(U r) const {
        U v=(r*K1)&bmask, dist=std::min(v,(-v)&bmask);
        return dist<length ? length-dist : 0;
    }
    U sum_below(U stop) const {
        if (stop==bmask+1) return length*length;
        U block=stop>>block_bits,total=prefix[block];
        for (U i=block<<block_bits;i<stop;++i) total+=weight(i);
        return total;
    }
    U consecutive(U start,U count) const {
        U full=(count/(bmask+1))*length*length;
        count&=bmask;start&=bmask;
        U end=start+count;
        if (end<=bmask+1) return full+sum_below(end)-sum_below(start);
        return full+length*length-sum_below(start)+sum_below(end-bmask-1);
    }
};

Wide center_mass(const Audit& a,const Middle& middle,Center c) {
    int f=1<<a.s2;
    int shift=a.f.n-2*a.f.b;
    long long step=1ll<<shift;
    Wide total=0;
    for (int lowdiff=1-f;lowdiff<f;++lowdiff) {
        U raw=I1*U(lowdiff)+c.value-G;
        long long low=raw&(step-1),W=a.W;
        long long first=-((W+low)/step),last=(W-low)/step;
        if (W<low) last=-1;
        U high=(raw>>shift)&middle.bmask;
        total+=Wide(f-std::abs(lowdiff))*middle.consecutive(U(first)-high,last-first+1);
    }
    return total;
}

U exact_masks(const Audit& a,Center c) {
    U counts[16]{};counts[1]=1;
    for (int r=0;r<a.k;++r) {
        U dst[16]{};
        int out=2*((U(c.x)>>r)&1)+((U(c.y)>>r)&1);
        for (int active=1;active<16;++active) if (counts[active]) {
            for (int gh=0;gh<2;++gh) for (int gl=0;gl<2;++gl) {
                int next=a.dp.next[0][8*(4*gh+gl)+out][active];
                dst[(next&15)|(next>>4)]+=counts[active];
            }
        }
        std::copy(dst,dst+16,counts);
    }
    int sign=2*(c.x<0)+(c.y<0);U total=0;
    for (int active=1;active<16;++active) if (active&(1<<sign)) total+=counts[active];
    return total;
}

U hull_masks(int d,Center c) {
    int lo=std::abs(c.x-c.y),hi=2*d-std::abs(c.x+c.y);
    auto below=[&](int j)->U {
        if (j<=0) return 0;
        if (j<=d+1) return U(j)*(j+1)/2;
        int n=2*d+1-j;
        return U(d+1)*(d+1)-U(n)*(n+1)/2;
    };
    return lo>hi?0:below(hi+1)-below(lo);
}

int main(int argc,char** argv) try {
    if (argc!=4) throw std::runtime_error("target_mean n k directions_file");
    int n=std::stoi(argv[1]),k=std::stoi(argv[2]);
    if (!(n==12&&k==1) && !(n==64&&k>=4&&k<=8)) throw std::runtime_error("unsupported target-mean experiment");
    Audit a(n,k,argv[3]);
    Middle middle(a.f.b,k);
    Wide exact=0,hull=0,box=0;
    U gap=a.mm+1-(a.centers.back().value-a.centers.front().value);
    for (size_t i=1;i<a.centers.size();++i)
        gap=std::min(gap,a.centers[i].value-a.centers[i-1].value);
    if (n==64 && gap<=2*a.W) throw std::runtime_error("center intervals overlap");
    for (auto c:a.centers) {
        Wide mass=center_mass(a,middle,c);
        U em=exact_masks(a,c),hm=hull_masks(a.d,c);
        if (em>hm || hm>U(1<<(2*k))) throw std::runtime_error("mask count ordering");
        if (n==12) {
            U direct=0;
            for (U h=0;h<=a.mm;++h) if ((h&a.clear)==h)
                for (U l=0;l<=a.mm;++l) if ((l&a.clear)==l) {
                    U v=(I1*(h-l)+c.value-G)&a.mm;
                    direct+=std::min(v,(-v)&a.mm)<=a.W;
                }
            if (mass*middle.length!=direct) throw std::runtime_error("small center mass");
            U direct_masks=0;
            for (int gh=0;gh<=a.d;++gh) for (int gl=0;gl<=a.d;++gl) {
                bool exists=false;
                for (int x=0;x<=a.d;++x) for (int y=0;y<=a.d;++y)
                    exists |= x-y==c.x && (x^gh)-(y^gl)==c.y;
                direct_masks+=exists;
            }
            if (direct_masks!=em) throw std::runtime_error("small mask count");
        }
        exact+=mass*em;hull+=mass*hm;box+=mass*U(1<<(2*k));
    }
    int denom_power=2*k+2*a.s2+3*(a.f.b-k)-n;
    std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"min_center_gap\":"<<gap<<",\"interval_length\":"<<2*a.W+1
        <<",\"disjoint\":"<<(gap>2*a.W?"true":"false")<<",\"leaf_denominator_power\":"<<denom_power
        <<",\"box_numerator\":"<<decimal(box)<<",\"hull_numerator\":"<<decimal(hull)
        <<",\"two_digit_numerator\":"<<decimal(exact)<<"}\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
