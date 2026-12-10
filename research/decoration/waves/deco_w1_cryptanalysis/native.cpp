#include "tile.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <random>
#include <vector>
#define main reference_main
#include "../../ref/worldtodecoration.cpp"
#undef main
using namespace deco;
using std::cout;
std::mt19937_64 gen(0xf7a5d31);
unsigned val(int x) { return x ? std::countr_zero(U(x)) : 64; }
U inverse(U x) {
    U i=1;
    for(int b=1;b<64;b*=2) i*=2-x*i;
    return i;
}
U cutword(State st,unsigned guard,unsigned bits) {
    unsigned h=15-guard;
    return ((st.l>>h)+(st.h>>h)+(st.l>>(17+h))) & mask(bits+guard);
}
void native() {
    unsigned long long cases=0,borrow=0;
    U misses=0,qualified=0;
    for(unsigned i=0;i<120000;++i) {
        U s=gen(),u=s^silver;
        int acoord=int(gen()%3750001)-1875000,bcoord=int(gen()%3750001)-1875000;
        int x=acoord,z=bcoord;
        int t=1<<int(i%21);
        switch(i%12) {
        case 0:x=z=0;break; case 1:x=t;z=0;break;case 2:x=0;z=-t;break;
        case 3:x=t;z=-t;break;case 4:x=-t;z=-t;break;case 5:x=5;z=7;break;
        case 6:x=(1<<19);z=3*(1<<19);break; case 7:x=1;z=2*t*(t<(1<<19));break;
        default:break;
        }
        Xoroshiro128PlusPlus ref;
        ref.xSetSeed(s);
        State st{mix(u),mix(u+gold)};
        assert(st.l==ref.lo && st.h==ref.hi);
        auto [a,b]=ab(st);
        assert(a==(U(ref.nextLongJ())|1) && b==(U(ref.nextLongJ())|1));
        U d=(16*(U(x)*a+U(z)*b))^s;
        U raw[4];
        for(unsigned k=0;k<4;++k) {
            raw[k]=st.out();
            U e=(((st.l+st.h)>>47)+(st.l&mask(17)))>>17;
            assert((raw[k]>>17)==((st.l+st.h+(st.l>>17)+e)&mask(47)));
            for(unsigned g:{0U,1U,4U,8U,14U,15U}) {
                unsigned p=1+i%27;
                U window=cutword(st,g,p), target=(raw[k]>>32)&mask(p);
                bool ok=false;
                for(unsigned c=0;c<=(g==15?1U:2U);++c)
                    ok |= (((window+c)>>g)&mask(p))==target;
                assert(ok);
            }
            st.advance();
        }
        borrow+=raw[1]>>63;
        if(!x && !z) { assert(d==s);continue; }
        unsigned vx=val(x),vz=val(z),v=std::min(vx,vz),q=5+v,h=60-v;
        assert(((d^s^((U(x)+U(z))<<4))&mask(q))==0);
        U p=U(std::int64_t(x)/(1LL<<v)), r=U(std::int64_t(z)/(1LL<<v)),w=(d^s)>>(v+4);
        unsigned prime=((w-(p+r))>>1)&1;
        assert(prime==(((raw[1]>>33)&p&1)^((raw[3]>>33)&r&1)));
        U top=(p&1)?(w-r*b)*inverse(p):(w-p*a)*inverse(r);
        assert(((top^((p&1)?a:b))&mask(h))==0);
        for(unsigned n:{6U,15U,32U,37U,63U,64U}) {
            U al=a&mask(n>4+vx?n-4-vx:0),bl=b&mask(n>4+vz?n-4-vz:0);
            assert((((U(x)*al+U(z)*bl)*16^d^s)&mask(n))==0);
        }
        if(vx<vz) {
            unsigned n=std::min(64U,5+vz);
            assert((((U(x)*a+U(z))*16^d^s)&mask(n))==0);
        }
        U mate=u^(U(1)<<29)^(U(1)<<59);
        auto folded=[](U a){return a^(a>>30);};
        assert((folded(u)^folded(mate))==(U(1)<<59));
        bool good=((u+gold)^(mate+gold))==((U(1)<<29)|(U(1)<<59));
        assert(good==((((u+gold)^u)&((U(1)<<29)|(U(1)<<59)))==0));
        qualified+=good;misses+=!good;
        ++cases;
    }
    cout<<"native reference nonorigin="<<cases<<" total=120000 sign_borrow_a="<<borrow
        <<" aligned_mates="<<qualified<<"/"<<(qualified+misses)<<"\n";
}
template<unsigned B> void tile_test(int count) {
    Tile<B> tab; U tested=0;
    for(int i=0;i<count;++i) {
        U base=i<3?(i==0?0:i==1?~U(0):0-gold):gen();
        tab.visit(base,[&](U u,State st){
            Xoroshiro128PlusPlus ref;ref.xSetSeed(u^silver);
            assert(st.l==ref.lo && st.h==ref.hi);
            ++tested;
        });
    }
    cout<<"tile b="<<B<<" complete_cases="<<count<<" state_pairs="<<tested<<"\n";
}
// Certify the first informative bit on every native seed residue through q=25.
void prefix(unsigned bits) {
    U max_trials=0,total=0;
    for(U residue=0;residue<(U(1)<<bits);++residue) {
        unsigned seen=0,k=0;
        do {
            U s=residue+(U(k++)<<bits),u=s^silver;
            State st{mix(u),mix(u+gold)};
            st.advance(); unsigned a=(st.out()>>33)&1;
            st.advance();st.advance(); unsigned b=(st.out()>>33)&1;
            seen |= 1U<<(a+2*b);
            assert(k<1000);
        } while(std::popcount(seen)<3);
        total+=k;max_trials=std::max(max_trials,U(k));
    }
    cout<<"prefix bits="<<bits<<" residues="<<(U(1)<<bits)<<" state_pairs="<<total
        <<" max_trials="<<max_trials<<" min_distinct_pair_values=3\n";
}
template<unsigned B> void bench(unsigned repeats) {
    Tile<B> tab;
    unsigned n=tab.n;
    U base0=(gen()&~(tab.digits|31)) | ((5504131388542975368ULL^silver^192)&31);
    std::vector<std::pair<U,U>> results;
    for(bool use:{false,true,true,false,true,false}) {
        U hits=0,checksum=0;
        auto start=std::chrono::steady_clock::now();
        for(unsigned i=0;i<repeats;++i) {
            U base=(base0^(U(i)<<5))&~tab.digits;
            auto check=[&](U u,State st) {
                st.advance();U a=(st.out()>>32)|1;
                st.advance();st.advance();U b=(st.out()>>32)|1;
                U v=16*(5*a+7*b)^(u^silver);
                hits+=std::uint32_t(v)==std::uint32_t(5504131388542975368ULL);
                checksum+=std::uint32_t(v);
            };
            if(use) tab.visit(base,check);
            else for(unsigned p=0;p<n;++p) for(unsigned q=0;q<n;++q) {
                U u=base | (U(p)<<tab.m) | (U(q)<<tab.j);
                check(u,State{mix(u),mix(u+gold)});
            }
        }
        double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        results.emplace_back(hits,checksum);
        assert(results.front()==results.back());
        cout<<"bench b="<<B<<" tiled="<<use<<" Mcandidates/s="<<std::fixed<<std::setprecision(2)
            <<(double(n)*n*repeats/1e6/sec)<<" checksum="<<checksum<<"\n";
    }
}
bool axis_hit(State initial,U s,U d,int c,bool second) {
    unsigned v=val(c),h=60-v;
    U residue=(((d^s)>>(4+v))*inverse(U(std::int64_t(c)/(1LL<<v))))&mask(h);
    if(second) {initial.advance();initial.advance();}
    State low=initial;low.advance();
    U rawlow=low.out()>>32;
    if((rawlow|1)!=(residue&mask(32))) return false;
    return (((initial.out()>>32)-(rawlow>>31))&mask(h-32))==(residue>>32);
}
bool guard_hit(State st,U s,U d,int x,int z) {
    unsigned v=std::min(val(x),val(z)),p=16,g=4;
    st.advance();U w1=cutword(st,g,p);
    st.advance();st.advance();U w3=cutword(st,g,p);
    U target=(d^s)>>(4+v);
    U px=U(std::int64_t(x)/(1LL<<v)),pz=U(std::int64_t(z)/(1LL<<v));
    for(U i:{0U,2U}) for(U j:{0U,2U}) {
        U a=((w1+i)>>g)|1,b=((w3+j)>>g)|1;
        if(((px*a+pz*b-target)&mask(p))==0) return true;
    }
    return false;
}
void tile_lists() {
    Tile<4> tile;
    std::array<std::pair<int,int>,10> coords={{{5,7},{1,0},{0,1},{1,1},{1,-1},
        {-32,0},{0,-1048576},{1,1048576},{1048576,1048576},{-1875000,1874999}}};
    U hits=0,checked=0;
    for(auto [x,z]:coords) for(unsigned k=0;k<128;++k) {
        U chosen=gen(),planted=chosen^silver;
        Xoroshiro128PlusPlus root;root.xSetSeed(planted);
        U a=U(root.nextLongJ())|1,b=U(root.nextLongJ())|1;
        U d=(16*(U(x)*a+U(z)*b))^planted;
        if(k&1) d^=U(1)<<30;
        std::vector<U> direct,filtered;
        tile.visit(chosen,[&](U u,State st) {
            U s=u^silver;Xoroshiro128PlusPlus ref;ref.xSetSeed(s);
            U a=U(ref.nextLongJ())|1,b=U(ref.nextLongJ())|1;
            if(((16*(U(x)*a+U(z)*b))^s)==d) direct.push_back(s);
            unsigned q=5+std::min(val(x),val(z));
            if((s^d^((U(x)+U(z))<<4))&mask(q)) return;
            if(!x || !z) {
                if(axis_hit(st,s,d,x?x:z,!x)) filtered.push_back(s);
            } else if(guard_hit(st,s,d,x,z)) {
                auto [aa,bb]=ab(st);
                if(((16*(U(x)*aa+U(z)*bb))^s)==d) filtered.push_back(s);
            }
        });
        assert(direct==filtered);
        if(!(k&1)) assert(std::find(filtered.begin(),filtered.end(),planted)!=filtered.end());
        hits+=filtered.size();checked+=tile.n*tile.n;
    }
    cout<<"native complete tile list comparisons=1280 examined="<<checked<<" hits="<<hits<<"\n";
}
int main(int argc,char**argv) {
    std::string mode=argc>1?argv[1]:"check";
    if(mode=="prefix") {prefix(argc>2?std::stoi(argv[2]):26);return 0;}
    if(mode=="bench") {bench<4>(16384);bench<6>(1024);bench<8>(64);return 0;}
    native();tile_lists();tile_test<1>(1000);tile_test<4>(2000);tile_test<6>(450);tile_test<8>(50);tile_test<10>(3);
}
