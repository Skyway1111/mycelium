#include "audit_core.hpp"

struct Event { unsigned x,y; long long w; };
struct Ramp {long long slope=0;S moment=0;};

std::string decimal(S x) {
    if (x<0) throw std::runtime_error("negative mass");
    std::string s;
    do {s+=char('0'+x%10);x/=10;} while(x);
    return {s.rbegin(),s.rend()};
}

// Split the eight-state transfer at its middle digit and reuse both contractions.
struct MaskCounter {
    using Finals=std::array<unsigned,4>;
    using Layer=std::array<Finals,256>;
    std::vector<std::vector<std::pair<int,unsigned>>> low;
    std::vector<Layer> high;
    std::vector<int> spread;
    int split,mask_word;
    explicit MaskCounter(const Audit& a):split(3*(a.k/2)),mask_word(a.d) {
        spread.resize(a.d+1);
        for (int v=1;v<=a.d;++v) spread[v]=8*spread[v/2]+(v&1);
        low.resize(1<<split);
        for (int code=0;code<int(low.size());++code) {
            unsigned states[256]{};states[1]=1;
            for (int bit=0;bit<split;bit+=3) {
                unsigned dst[256]{};int out=(code>>bit)&7;
                for (int st=1;st<256;++st) if (states[st])
                    for (int pattern=0;pattern<16;++pattern)
                        dst[a.dp.next[1][8*pattern+out][st]]+=states[st];
                std::copy(dst,dst+256,states);
            }
            for (int st=1;st<256;++st) if (states[st]) low[code].push_back({st,states[st]});
        }
        high.resize(1);
        for (int st=1;st<256;++st) for (int sign=0;sign<4;++sign)
            high[0][st][sign]=bool(st&((1<<sign)|(1<<(4+sign))));
        for (int r=a.k/2;r<a.k;++r) {
            std::vector<Layer> next(high.size()*8);
            for (int code=0;code<int(next.size());++code) for (int st=1;st<256;++st) {
                auto& dest=next[code][st];
                for (int p=0;p<16;++p) {
                    auto& src=high[code/8][a.dp.next[1][8*p+(code&7)][st]];
                    for (int sign=0;sign<4;++sign) dest[sign]+=src[sign];
                }
            }
            high.swap(next);
        }
    }
    U count(Center c,int z) const {
        int code=4*spread[z]+2*spread[c.x&mask_word]+spread[c.y&mask_word];
        const auto& suffix=high[code>>split];
        int sign=2*(c.x<0)+(c.y<0);U total=0;
        for (auto [st,w]:low[code&((1<<split)-1)]) total+=U(w)*suffix[st][sign];
        return total;
    }
};

// Dynamic sum of cyclic triangles max(0,H-dist(y,c)). Each has three slope changes.
struct Tents {
    int B,H;
    std::vector<unsigned> knots;
    std::vector<int> cuts;
    std::vector<Ramp> tree;
    long long slope=0;S origin=0;
    Tents(int period,int length,const std::vector<Event>& events):B(period),H(length) {
        std::vector<bool> used(B);
        for (const auto& ev:events) used[ev.y]=true;
        std::vector<bool> change(B);
        for (int c=0;c<B;++c) if (used[c]) {
            change[(c-H)&(B-1)]=change[c]=change[(c+H)&(B-1)]=true;
        }
        for (int y=0;y<B;++y) {
            if ((y&255)==0) cuts.push_back(knots.size());
            if (y && change[y]) knots.push_back(y);
        }
        cuts.push_back(knots.size());
        tree.resize(knots.size()+1);
    }
    int rank(unsigned y) const {
        int b=y>>8;
        return std::upper_bound(knots.begin()+cuts[b],knots.begin()+cuts[b+1],y)-knots.begin();
    }
    void corner(unsigned y,long long w) {
        if (!y) return;
        S m=S(w)*y;
        for (size_t i=rank(y);i<tree.size();i+=i&-i) {
            tree[i].slope+=w;tree[i].moment+=m;
        }
    }
    void add(unsigned c,long long w) {
        int dist=std::min(int(c),B-int(c));
        if (dist<H) origin+=S(w)*(H-dist);
        if (c>0 && int(c)<=H) slope+=w;
        else if (!c || int(c)>B-H) slope-=w;
        corner((c-H)&(B-1),w);corner(c,-2*w);corner((c+H)&(B-1),w);
    }
    S value(unsigned y) const {
        long long s=slope;S moment=0;
        for (int i=rank(y);i;i-=i&-i) {s+=tree[i].slope;moment+=tree[i].moment;}
        return origin+S(y)*s-moment;
    }
};

int main(int argc,char**argv) try {
    if (argc!=4 && argc!=6) throw std::runtime_error("ideal_mean n k directions_file [first_top past_top]");
    int n=std::stoi(argv[1]),k=std::stoi(argv[2]);
    bool small=(n==12&&k==1)||((n==16||n==20)&&k==2);
    if (!small && !(n==64&&k>=4&&k<=8)) throw std::runtime_error("unsupported native mean");
    Audit a(n,k,argv[3]);
    MaskCounter masks(a);
    int first_top=argc==6 ? std::stoi(argv[4]) : 0, past_top=argc==6 ? std::stoi(argv[5]) : a.d+1;
    if (first_top<0||past_top>a.d+1||past_top<=first_top) throw std::runtime_error("invalid top interval");
    U gap=a.mm+1-(a.centers.back().value-a.centers.front().value);
    for (size_t i=1;i<a.centers.size();++i) gap=std::min(gap,a.centers[i].value-a.centers[i-1].value);
    if (n==64 && gap<=2*a.W) throw std::runtime_error("ambiguous lower center");
    int b=a.f.b, stepbits=n-2*b;
    int B=1<<b,H=B>>k,F=1<<a.s2;
    long long step=1ll<<stepbits,W=a.W;
    std::vector<Event> events;
    U queries=0;S literal=0;
    for (auto c:a.centers) for (int z=first_top;z<past_top;++z) {
        U accepted=masks.count(c,z);
        if (!accepted) continue;
        if (small) {
            U reference=0;
            for (int w=0;w<(1<<(4*k));++w) {
                int a1=w>>(3*k),a2=(w>>(2*k))&a.d,b1=(w>>k)&a.d,b2=w&a.d;
                bool ok=false;
                for (int h=0;h<=a.d;++h) for (int l=0;l<=a.d;++l)
                    ok|=((h-l)&a.d)==z && (h^a1)-(l^b1)==c.x && (h^a2)-(l^b2)==c.y;
                reference+=ok;
            }
            if (accepted!=reference) throw std::runtime_error("small mask count");
        }
        for (int t=1-F;t<F;++t) {
            U raw=I1*(U(t)+(U(c.x)<<a.s1)+(U(c.y)<<a.s2)+(U(z)<<a.bits))-G;
            U low=raw&(step-1);
            long long first=-((W+static_cast<long long>(low))/step),last=(W-static_cast<long long>(low))/step;
            if (W<static_cast<long long>(low)) last=-1;
            int baselow=(raw>>stepbits)&(B-1),basehigh=(raw>>(stepbits+b))&(B-1);
            long long coeff=accepted*(F-std::abs(t));++queries;
            long long min_v=(first-baselow-(B-1))/B-1,max_v=(last-baselow)/B+1;
            for (long long v=min_v;v<=max_v;++v) {
                long long lo=std::max(0ll,first-baselow-v*B),hi=std::min<long long>(B-1,last-baselow-v*B);
                if (lo>hi) continue;
                unsigned cy=K1*U(v-basehigh)&(B-1);
                events.push_back({unsigned(lo),cy,coeff});
                if (hi+1<B) events.push_back({unsigned(hi+1),cy,-coeff});
            }
            if (small) for (int mid=1-H;mid<H;++mid) for (int high=1-H;high<H;++high) {
                U d=(raw+I1*(U(mid)+(U(high)<<b))*step)&a.f.m;
                if (std::min(d,(-d)&a.f.m)<=a.W)
                    literal+=S(coeff)*(H-std::abs(mid))*(H-std::abs(high));
            }
        }
    }
    std::sort(events.begin(),events.end(),[](auto a,auto b){return a.x<b.x || (a.x==b.x && a.y<b.y);});
    Tents tents(B,H,events);size_t i=0;S sum=0;
    for (int x=0;x<B;++x) {
        while (i<events.size() && int(events[i].x)==x) {
            unsigned y=events[i].y;long long w=0;
            do {w+=events[i++].w;} while (i<events.size()&&int(events[i].x)==x&&events[i].y==y);
            if (w) tents.add(y,w);
        }
        int mid=(K1*U(x))&(B-1);
        if (mid>=B/2) mid-=B;
        if (std::abs(mid)>=H) continue;
        unsigned y=(K1*((I1*U(mid))>>b))&(B-1);
        sum+=(H-std::abs(mid))*tents.value(y);
    }
    if (small && literal!=sum) throw std::runtime_error("small cyclic range sum");
    std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"disjoint\":"<<(gap>2*a.W?"true":"false")
        <<",\"leaf_denominator_power\":"<<4*k+2*a.s2+4*(b-k)-n<<",\"ideal_numerator\":"<<decimal(sum)
        <<",\"first_top\":"<<first_top<<",\"past_top\":"<<past_top<<",\"weighted_queries\":"<<queries<<",\"events\":"<<events.size()<<",\"knots\":"<<tents.knots.size()<<"}\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
