// Deterministic communication between two owners of seed bits.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

using U=std::uint64_t;
using Wide=__uint128_t;
U mask(int w) { return w==64 ? ~U{} : (U{1}<<w)-1; }
U inv(U d) { U x=1; for(int k=1;k<64;k*=2) x*=2-d*x; return x; }
void check(bool ok) { if(!ok) throw std::logic_error("protocol mismatch"); }
using Taps=std::vector<std::pair<int,int>>;
U coefficient(const Taps& t) {
    U v=0; for(auto [e,c]:t) v+=U(c)<<e; return v;
}
struct Ratio { Taps p,q; U value() const { return coefficient(p)*inv(coefficient(q)); } };
struct Mixer {
    int n,a,b; U all,g,k1,k2;
    U operator()(U u) const { u&=all; U y=(u^(u>>a))*k1&all; return (y^(y>>b))*k2&all; }
};
struct Mat {
    std::array<std::array<U,256>,8> byte{};
    explicit Mat(const std::vector<U>& columns) {
        for(size_t i=0;i<columns.size();++i) for(int j=0;j<256;++j)
            if((j>>(i%8))&1) byte[i/8][j]^=columns[i];
    }
    U operator()(U x) const {
        U y=0; for(int j=0;j<8 && x;++j,x>>=8) y^=byte[j][x&255]; return y;
    }
};
struct State { std::array<U,10> word{}; int carry=0; };
enum Kind { SendBits, SendCarry, Reset, AddRun, Shift, Product };
struct Op { Kind kind; int side,src,dst,start,width,stage; U bits; };
struct Stats { U messages=0, rectangles=0, singletons=0, matches=0, joins=0; };
struct Run {int side,p,w;};
struct Solver {
    const Mixer& f; const std::array<Ratio,2>& coeff; const Mat& l; const Mat& h;
    U target,owners[2]; std::vector<Run> runs; std::vector<Op> ops; Stats st; std::set<U> ans;
    Solver(const Mixer& mix,const std::array<Ratio,2>& ratios,const Mat& ml,const Mat& mh,U t,U S)
        : f(mix),coeff(ratios),l(ml),h(mh),target(t),owners{S,mix.all^S} {
        for(int i=0;i<f.n;++i) {
            int s=(S>>i)&1 ? 0 : 1;
            if(runs.empty() || runs.back().side!=s) runs.push_back({s,i,0});
            ++runs.back().w;
        }
        ops.push_back({Reset,0,0,0,0,0,0,0});
        for(auto [who,p,w]:runs) {
            ops.push_back({AddRun,who,0,1,p,w,0,0});
            if(p+w<f.n) ops.push_back({SendCarry,who,0,0,0,0,0,0});
        }
        for(int branch=0;branch<2;++branch) {
            int i=2+4*branch;
            shift(branch,i,f.a); product(i,i+1,0);
            shift(i+1,i+2,f.b); product(i+2,i+3,1);
        }
    }
    void send(int s,int reg,U bits) { if(bits) ops.push_back({SendBits,s,reg,0,0,0,0,bits}); }
    void shift(int src,int dst,int distance) {
        for(int s=0;s<2;++s) send(s,src,owners[s]&(owners[1-s]<<distance));
        for(int s=0;s<2;++s) ops.push_back({Shift,s,src,dst,distance,0,0,0});
    }
    U leaks(int s,const Taps& taps) const {
        U bits=0; for(auto [e,c]:taps) if(c && e) bits|=owners[s]&(owners[1-s]>>e);
        return bits;
    }
    void product(int src,int dst,int stage) {
        const auto& r=coeff[stage];
        for(int s=0;s<2;++s) send(s,src,leaks(s,r.p));
        ops.push_back({Reset,0,0,0,0,0,0,0});
        for(auto [s,p,w]:runs) {
            ops.push_back({Product,s,src,dst,p,w,stage,0});
            send(s,dst,leaks(s,r.q)&(mask(w)<<p));
            if(p+w<f.n) ops.push_back({SendCarry,s,0,0,0,0,0,0});
        }
    }
    void work(const Op& op,State& e) const {
        auto [kind,side,src,dst,p,w,stage,unused]=op;
        if(kind==Shift) { e.word[dst]=(e.word[src]^(e.word[src]>>p))&owners[side]; return; }
        U bm=mask(w);
        if(kind==AddRun) {
            Wide v=Wide((e.word[src]>>p)&bm)+((f.g>>p)&bm)+e.carry;
            e.word[dst]|=(U(v)&bm)<<p; e.carry=int(v>>w); return;
        }
        const auto& r=coeff[stage];
        for(int i=p;i<p+w;++i) {
            int v=e.carry;
            for(auto [tap,c]:r.p) if(tap<=i) v+=c*int((e.word[src]>>(i-tap))&1);
            for(auto [tap,c]:r.q) if(tap && tap<=i) v-=c*int((e.word[dst]>>(i-tap))&1);
            int y=unsigned(v)&1;
            e.word[dst]|=U(y)<<i;
            e.carry=(v-r.q.front().second*y)/2;
        }
    }
    void accept(U u) {
        if((l(f(u))^h(f(u+f.g)))==target) check(ans.insert(u).second);
    }
    using Lists=std::array<std::vector<State>,2>;
    void visit(size_t pos,Lists data) {
        while(pos<ops.size()) {
            if(data[0].size()==1 || data[1].size()==1) {
                st.singletons+=data[0].size()*data[1].size();
                for(const auto& a:data[0]) for(const auto& b:data[1])
                    accept((a.word[0]&owners[0])|(b.word[0]&owners[1]));
                return;
            }
            const auto& op=ops[pos++];
            if(op.kind==Reset) {
                for(auto& list:data) for(auto& e:list) e.carry=0;
                continue;
            }
            if(op.kind!=SendCarry && op.kind!=SendBits) {
                for(auto& e:data[op.side]) work(op,e);
                continue;
            }
            int s=op.side;
            std::map<U,std::vector<State>> groups;
            for(auto& e:data[s]) {
                U key=op.kind==SendCarry ? U(std::int64_t(e.carry)) : e.word[op.src]&op.bits;
                groups[key].push_back(std::move(e));
            }
            st.messages+=groups.size();
            auto receive=[&](std::vector<State>& list,U key) {
                for(auto& e:list) {
                    if(op.kind==SendCarry) e.carry=int(std::bit_cast<std::int64_t>(key));
                    else e.word[op.src]|=key;
                }
            };
            if(groups.size()==1) {
                auto& group=*groups.begin();
                data[s]=std::move(group.second); receive(data[1-s],group.first);
                continue;
            }
            for(auto& [key,records]:groups) {
                Lists next; next[s]=std::move(records); next[1-s]=data[1-s];
                receive(next[1-s],key); visit(pos,std::move(next));
            }
            return;
        }
        ++st.rectangles;
        st.joins+=data[0].size()*data[1].size();
        std::map<U,std::vector<U>> dict;
        for(const auto& e:data[0]) {
            U key=l(e.word[5]&owners[0])^h(e.word[9]&owners[0]);
            dict[key].push_back(e.word[0]&owners[0]);
        }
        for(const auto& e:data[1]) {
            U key=target^l(e.word[5]&owners[1])^h(e.word[9]&owners[1]);
            auto it=dict.find(key); if(it==dict.end()) continue;
            for(U left:it->second) {
                ++st.matches;
                U u=left|(e.word[0]&owners[1]);
                check((l(f(u))^h(f(u+f.g)))==target && ans.insert(u).second);
            }
        }
    }
    void run(U seed,U free) {
        Lists lists;
        for(int s=0;s<2;++s) {
            U var=free&owners[s],fixed=(seed&~free)&owners[s],x=0;
            do { State e; e.word[0]=fixed|x; lists[s].push_back(e); x=(x-var)&var; } while(x);
        }
        visit(0,std::move(lists));
    }
};
std::vector<U> basis(int n,std::mt19937_64& rng) {
    std::vector<U> v; for(int j=0;j<n;++j) v.push_back(U{1}<<j);
    for(int j=0;j<8*n;++j) { int a=rng()%n,b=rng()%n; if(a!=b) v[a]^=v[b]; }
    return v;
}
void test(int n,int mode) {
    std::mt19937_64 rng(171711+3*n+mode);
    U m=mask(n),S=0;
    int a=(30*n+32)/64,b=(27*n+32)/64;
    for(int j=0;j<n;++j) if(j%a<a/2) S|=U{1}<<j;
    std::array<Ratio,2> r{Ratio{{{0,3}},{{0,5}}},Ratio{{{0,5}},{{0,7}}}};
    if(mode==1) {
        r[0].p.emplace_back(n/2,-1); r[0].q.emplace_back(n-2,1);
        r[1].p.emplace_back(n-3,-1); r[1].q.emplace_back(n/2,1);
        // Exchange three noncontiguous intervals as well as full carries.
        S=(mask(n/4)<<1)|(mask(n/4)<<(n/2));
    }
    if(mode==4) { r[0]={{{0,3}},{{0,13}}}; r[1]={{{0,13}},{{0,3}}}; }
    if(mode==2) { r[0]={{{0,1}},{{0,1}}}; r[1]=r[0]; }
    auto lv=basis(n,rng),hv=basis(n,rng);
    if(mode==1) {
        // Complementary output images give rank n with both halves singular.
        for(U& v:lv) v&=mask(n/2);
        for(U& v:hv) v&=m^mask(n/2);
    }
    Mat l(lv),h(hv);
    Mixer f{n,a,b,m,mode==2 ? U{} : rng()&m,r[0].value(),r[1].value()};
    U seed=rng()&m, free=m;
    if(n==64) {
        free=0;
        while(std::popcount(free)<14) free|=U{1}<<(rng()%64);
        if(mode==2) { free=mask(8)|(mask(8)<<32); S=mask(4)|(mask(4)<<32); }
    }
    if(mode==3) { f.g=0; int d=std::min(b,18); free=mask(d); S=mask(d/2); }
    U target=mode==0 && (n%3==0) ? rng()&m : l(f(seed))^h(f(seed+f.g));
    Solver sol(f,r,l,h,target,S); sol.run(seed,free);
    std::set<U> brute;
    U x=0; do {
        U u=(seed&~free)|x;
        if((l(f(u))^h(f(u+f.g)))==target) brute.insert(u);
        x=(x-free)&free;
    } while(x);
    check(sol.ans==brute);
    U trials=U{1}<<std::popcount(free);
    check(sol.st.joins+sol.st.singletons==trials);
    std::cout<<n<<','<<mode<<','<<trials<<','<<sol.st.messages<<','<<sol.st.rectangles<<','
             <<sol.st.joins<<','<<sol.st.singletons<<','<<sol.st.matches<<','<<brute.size()<<std::endl;
}
int main(int argc,char** argv) {
    int lo=argc>1?std::stoi(argv[1]):12,hi=argc>2?std::stoi(argv[2]):24;
    std::cout<<"n,mode,seeds,message_groups,joined_rectangles,points_in_joins,singleton_checks,joined_answers,answers\n";
    for(int n=lo;n<=hi;++n) {
        test(n,0); test(n,1); test(n,3); test(n,4);
        if(n==12 || n==64) test(n,2);
    }
}
