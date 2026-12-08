#include "audit_core.hpp"

struct Preimage {
    U q, m, j=0;
    S low,high;
    U start=0,end=0;
    bool saturated=false;
    Preimage(U q_,U m_,Interval h,Interval l,U W):q(q_),m(m_) {
        S raw=l.lo-h.hi-S(q)*W;
        S width=h.hi-h.lo+l.hi-l.lo+2*S(q)*W;
        saturated=width>=S(m-1)||!q;
        low=-S(U(-raw)&(m-1));
        high=low+width;
    }
    bool advance() {
        if (saturated) {start=0;end=m-1;return j++==0;}
        while (j<=q+1) {
            S base=S(j++)*m;
            S first=std::max<S>(0,(base+low+q-1)/q);
            S last=base+high;
            if (last<0) continue;
            last=std::min<S>(m-1,last/q);
            if (first<=last) {start=U(first);end=U(last);return true;}
        }
        return false;
    }
};

U count_axes(Audit& audit,const Anchor& h,const Anchor& l,int num) {
    std::vector<Preimage> streams;
    for (int i=0;i<num;++i) {
        streams.emplace_back(audit.qs[i],audit.mm+1,h.intervals[i],l.intervals[i],audit.W);
        if (!streams.back().advance()) return 0;
    }
    U total=0;
    while (true) {
        U lo=0,hi=audit.mm;
        for (const auto& s:streams) {lo=std::max(lo,s.start);hi=std::min(hi,s.end);}
        if (lo<=hi) total+=hi-lo+1;
        for (auto& s:streams) if (s.end==hi && !s.advance()) return total;
    }
}

struct Union {
    // Centers arrive sorted. Union size equals the circle length minus the gaps.
    U m,diameter,first=0,last=0,uncovered=0,n=0;
    void add(U x) {
        if (!n) first=x;
        else if (x-last>diameter) uncovered+=x-last-diameter;
        last=x; ++n;
    }
    U size() const {
        if (!n) return 0;
        U wrap=m-(last-first);
        return m-uncovered-(wrap>diameter ? wrap-diameter : 0);
    }
};

int main(int argc,char** argv) try {
    if (argc!=6) throw std::runtime_error("volumes n k gamma_H gamma_L directions_file");
    int n=std::stoi(argv[1]),k=std::stoi(argv[2]);
    int gh=std::stoi(argv[3],nullptr,0),gl=std::stoi(argv[4],nullptr,0);
    int b=(27*n+32)/64;
    if (n<12||n>64||k<1||k>10||k>n-2*b||k>=b||gh<0||gl<0||gh>int(mask(k))||gl>int(mask(k)))
        throw std::runtime_error("unsupported experiment");
    Audit audit(n,k,argv[5]);
    auto h=audit.window_anchor(0,0,gh),l=audit.window_anchor(0,0,gl);
    Union box{audit.mm+1,2*audit.W+1}, hull=box,support=box;
    U steps=0;
    for (auto c:audit.centers) {
        box.add(c.value);
        int p=c.x+c.y-gh+gl,q=c.x-c.y+gh-gl;
        if (p < -2*(audit.d-gl)||p>2*(audit.d-gh)||q < -2*gl||q>2*gh) continue;
        hull.add(c.value);
        if (audit.dp.accepts(h,l,c.x,c.y,0,k,false,steps)) support.add(c.value);
    }
    auto check=[&](bool x) {if (!x) throw std::runtime_error("count audit failed");};
    int sum=gh+gl;
    check(hull.n==U(2*(2*audit.d-sum)*sum+2*audit.d+1));
    std::vector<int> counts={3,4,6,8,int(audit.qs.size())};
    std::sort(counts.begin(),counts.end());
    counts.erase(std::unique(counts.begin(),counts.end()),counts.end());
    std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"gamma_h\":"<<gh<<",\"gamma_l\":"<<gl
        <<",\"modulus\":"<<audit.mm+1<<",\"digit_centers\":"<<support.n<<",\"hull_centers\":"<<hull.n
        <<",\"support_residues\":"<<support.size()<<",\"hull_residues\":"<<hull.size()
        <<",\"box_residues\":"<<box.size()<<",\"axes_residues\":{";
    bool comma=false;
    for (int num:counts) if (num<=int(audit.qs.size())) {
        U size=count_axes(audit,h,l,num);
        check(size>=support.size() && (num!=3||size>=hull.size()));
        if (n<=20) {
            U brute=0;
            for (U v=0;v<=audit.mm;++v) {
                bool ok=true;
                for (int j=0;j<num;++j) {
                    S rad=S(audit.qs[j])*audit.W,lo=(v*audit.qs[j]&audit.mm)+h.intervals[j].lo-l.intervals[j].hi-rad;
                    S hi=(v*audit.qs[j]&audit.mm)+h.intervals[j].hi-l.intervals[j].lo+rad;
                    ok=ok && S(U(-lo)&audit.mm)<=hi-lo;
                }
                brute+=ok;
            }
            check(brute==size);
        }
        std::cout<<(comma?",":"")<<"\""<<num<<"\":"<<size;comma=true;
    }
    std::cout<<"}}\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
