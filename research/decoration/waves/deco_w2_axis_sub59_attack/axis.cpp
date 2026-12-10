#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#ifdef __AVX512BW__
#include <immintrin.h>
#endif
#include <limits>
#include <map>
#include <random>
#include <tuple>
#include <vector>

#define main decoration_reference_main
#include "../../ref/worldtodecoration.cpp"
#undef main

using U = uint64_t;
using Ref = Xoroshiro128PlusPlus;
constexpr U mask(int w) { return w == 64 ? ~U(0) : (U(1) << w) - 1; }
constexpr U invodd(U a) {
    U x = 1;
    for (int i=0; i<6; ++i) x *= 2-a*x;
    return x;
}
struct Coord { int x,z; };
struct Target {
    U d1,d2,ca,cb;
    Coord first,second;
    bool paired;
    U word(U s) const { return ca*((d1^s)>>4) + cb*((d2^s)>>4); }
};

template<int N> struct Word {
    static constexpr U M=mask(N), eff=mask(N-4);
    static constexpr int H=N/2;
    static constexpr int scale(int s) { return (s*N+32)/64; }
    static constexpr int a=scale(30), b=scale(27), c=scale(31), r=scale(17);
    static constexpr U lift=U(1)<<r;
    static constexpr U error=(2*lift+1)*mask(N-c)+(lift-1)+(U(2)<<H);
    static U rot(U v,int k) { return ((v<<k)|((v&M)>>(N-k)))&M; }
    static U product(U u) {
        u &= M;
        U y=((u^(u>>a))*Ref::kMix1)&M;
        return ((y^(y>>b))*Ref::kMix2)&M;
    }
    static U output(U l,U h) { return (rot((l+h)&M,r)+l)&M; }
    static void next(U &l,U &h) {
        U t=l^h;
        l=(rot(l,scale(49))^t^(t<<scale(21)))&M;
        h=rot(t,scale(28));
    }
    static std::pair<U,U> ab(U s) {
        U u=s^Ref::kSilver, x=product(u), y=product(u+Ref::kGolden);
        U l=x^(x>>c), h=y^(y>>c);
        auto draw=[&] {
            U p=output(l,h)>>H; next(l,h);
            U q=output(l,h)>>H; next(l,h);
            return (((p<<H)+q-((q>>(H-1))<<H))&M)|1;
        };
        U p=draw(); return {p,draw()};
    }
    static U dec(U s, Coord loc, std::pair<U,U> words) {
        return (s^(16*(loc.x*words.first+loc.z*words.second)))&M;
    }
    static Target observed(U d1,U d2,Coord first,Coord second,bool both) {
        Target t{d1,d2,1,0,first,second,both};
        if (both) {
            U det=U(first.x)*second.z-U(first.z)*second.x;
            assert(det&1);
            U inverse=invodd(det);
            t.ca=U(second.z)*inverse; t.cb=-U(first.z)*inverse;
        } else { assert(first.x==1 && first.z==0); }
        return t;
    }
    static Target target(U s, Coord first, Coord second, bool both) {
        auto words=ab(s);
        auto t=observed(dec(s,first,words),dec(s,second,words),first,second,both);
        assert((t.word(s)&eff)==(words.first&eff));
        return t;
    }
    static U axisDecoration(U s) {
        U u=s^Ref::kSilver,x=product(u),y=product(u+Ref::kGolden);
        U l=x^(x>>c),h=y^(y>>c),hi=output(l,h)>>H;
        next(l,h); U lo=output(l,h)>>H;
        return (s^(16*((hi<<H)+(lo|1)-((lo>>(H-1))<<H))))&M;
    }
    static bool hit(U s,const Target& t) {
        auto words=ab(s);
        return dec(s,t.first,words)==t.d1 && (!t.paired || dec(s,t.second,words)==t.d2);
    }
    static bool near(U x,U y) {
        return std::min((x-y)&eff,(y-x)&eff)<=error;
    }
};

struct Group { unsigned k,l,alpha,beta; U qs; };
struct Anchor { U base; unsigned sig; };
struct Counts { U tiles=0, groups=0, checks=0, records=0; };

// With b variable bits, an index profile contains one q posting per (p,q).
// The exact sorted index stores only the order. Each score is recoverable from two unary tables.
template<int N,int Bits> struct Search : Word<N> {
    using W=Word<N>;
    static constexpr int B=1<<Bits, jm=2*W::a-Bits, m=W::a-Bits, h=N-jm;
    static constexpr int width=std::min(N==64?14:10,N-4-W::H), cut=N-4-width, mod=1<<width;
    static constexpr U fields=(U(B-1)<<jm)|(U(B-1)<<m);
    static constexpr unsigned S=1U<<(2*h-1);
    static constexpr U lanes=mask(B);
    static constexpr unsigned guard=(W::error+(U(1)<<cut)-1)>>cut;
    static_assert(B<=64 && m>=5 && h<=W::b && jm>=N-W::a && jm>=W::b && h<16);
    struct IndexedGroup {
        Group g;
        std::vector<uint8_t> order;
        std::array<U,B> targetDelta{};
    };
    struct Profile {
        unsigned p0,q0;
        std::vector<IndexedGroup> groups;
        std::array<std::vector<unsigned>,2> byAlpha;
    };
    std::vector<Profile> profiles;
    using Planes=std::array<U,width>;
    std::vector<Planes> lp,hp;
    std::array<Planes,B> tp{};
    Target target;
    struct alignas(64) Lanes16 { std::array<uint16_t,B> v; };
    std::vector<Lanes16> wl,wr;
    std::array<Lanes16,B> wt{};
    bool sorted,packed;
    Counts count;
    std::vector<U> answers;
    explicit Search(Target t,bool index,bool simd):target(t),sorted(index),packed(simd) {
        for(unsigned dp:offsets(m)) for(unsigned dq:offsets(jm)) profiles.push_back(makeProfile(dp,dq));
        if(packed) packedTables(); else if(!sorted) bitTables();
    }
    static std::vector<unsigned> offsets(int pos) {
        unsigned k=(Ref::kGolden>>pos)&(B-1); return {k,(k+1)%B};
    }
    U delta(unsigned k,unsigned q) const {
        U raw=(U(k^q)<<m)|(U(q)<<jm);
        return (target.word(Ref::kSilver^raw)-target.word(Ref::kSilver))&W::eff;
    }
    static Anchor anchor(U u,unsigned k) {
        U v=((u^(u>>W::a)) & mask(jm) & ~(U(B-1)<<m))|(U(k)<<m);
        U y=(Ref::kMix1*v)&W::M, yl=y&mask(jm);
        U w=(yl^(yl>>W::b)) & ~(mask(h)<<(jm-W::b));
        unsigned t=((y>>jm)+Ref::kMix1*(u>>jm))&mask(h);
        unsigned d=(yl>>(jm-W::b))&mask(h);
        // Toggling the top bit in both t and d changes only bit N-1 of the product.
        unsigned top=t & (1U<<(h-1));
        unsigned sig=((d^top)<<(h-1))|(t^top);
        return {(Ref::kMix2*w)&W::eff,sig};
    }
    static U diff(unsigned sig,unsigned q) {
        unsigned d=sig>>(h-1), t=((sig&mask(h-1))+Ref::kMix1*q)&mask(h);
        return (Ref::kMix2*((U(t)<<jm)|(U(d^t)<<(jm-W::b))))&W::eff;
    }
    static U score(unsigned l,unsigned r,unsigned q,const IndexedGroup &g,unsigned dq) {
        return ((W::lift+1)*diff(l,q)+W::lift*diff(r,(q+dq)%B)-g.targetDelta[q])&W::eff;
    }
    Profile makeProfile(unsigned dp,unsigned dq) {
        Profile pr{dp,dq,{},{}};
        std::map<std::tuple<unsigned,unsigned,unsigned,unsigned>,U> keys;
        for(unsigned p=0;p<B;++p) for(unsigned q=0;q<B;++q) {
            keys[{p^q,((p+dp)^(q+dq))%B,(p+dp)/B,(q+dq)/B}] |= U(1)<<q;
        }
        for(auto [key,qs]:keys) {
            auto [k,l,a,b]=key;
            pr.byAlpha[a].push_back(pr.groups.size());
            auto &ig=pr.groups.emplace_back(IndexedGroup{{k,l,a,b,qs},{},{}});
            std::array<uint8_t,B> ids{};
            unsigned sz=0;
            for(U bits=qs;bits;bits&=bits-1) {
                unsigned q=std::countr_zero(bits);
                ids[sz++]=q; ig.targetDelta[q]=delta(k,q);
            }
            if (!sorted) continue;
            size_t pairs=size_t(S)*S;
            ig.order.resize(pairs*sz);
            for(unsigned ls=0;ls<S;++ls) for(unsigned rs=0;rs<S;++rs) {
                auto out=ig.order.begin()+(size_t(ls)*S+rs)*sz;
                std::copy_n(ids.begin(),sz,out);
                std::sort(out,out+sz,[&](unsigned x,unsigned y) {
                    return score(ls,rs,x,ig,dq)<score(ls,rs,y,ig,dq);
                });
            }
            count.records+=pairs*sz;
        }
        return pr;
    }
    static void planeInsert(Planes& v,unsigned q,U x) {
        U bin=(x&W::eff)>>cut;
        for(int i=0;i<width;++i) v[i]|=((bin>>i)&1)<<q;
    }
    void bitTables() {
        if constexpr(2*guard+3>=mod) return;
        lp.resize(S); hp.resize(S);
        for(unsigned s=0;s<S;++s) for(unsigned q=0;q<B;++q) {
            U f=diff(s,q);
            planeInsert(lp[s],q,(W::lift+1)*f);
            planeInsert(hp[s],q,W::lift*f);
        }
        for(unsigned k=0;k<B;++k) for(unsigned q=0;q<B;++q) planeInsert(tp[k],q,-delta(k,q));
        count.records=U(S)*B*2+B*B;
    }
    static unsigned rebase(unsigned sig,unsigned offset) {
        unsigned d=sig>>(h-1), t=((sig&mask(h-1))+Ref::kMix1*offset)&mask(h);
        unsigned top=t&(1U<<(h-1));
        return ((d^top)<<(h-1))|(t^top);
    }
    void packedTables() {
#ifdef __AVX512BW__
        if constexpr(N==64 && B==64) {
            wl.resize(S); wr.resize(S);
            for(unsigned s=0;s<S;++s) for(unsigned q=0;q<B;++q) {
                U f=diff(s,q);
                wl[s].v[q]=((W::lift+1)*f)>>44; wr[s].v[q]=(W::lift*f)>>44;
            }
            for(unsigned k=0;k<B;++k) for(unsigned q=0;q<B;++q) wt[k].v[q]=-delta(k,q)>>44;
            count.records=U(S)*B*2+B*B;
            return;
        }
#endif
        std::abort();
    }
    U packedMask(unsigned ls,unsigned rs,unsigned k,U center,U qs) const {
#ifdef __AVX512BW__
        if constexpr(N==64 && B==64) {
            constexpr unsigned g=(W::error+mask(44))>>44;
            __m512i low=_mm512_set1_epi16((center>>44)-g-2);
            __m512i span=_mm512_set1_epi16(2*g+3);
            U match=0;
            for(unsigned at=0;at<64;at+=32) {
                auto read=[&](const Lanes16& a){return _mm512_load_si512(a.v.data()+at);};
                __m512i s=_mm512_add_epi16(_mm512_add_epi16(read(wl[ls]),read(wr[rs])),read(wt[k]));
                match |= U(_mm512_cmplt_epu16_mask(_mm512_sub_epi16(s,low),span))<<at;
            }
            return match&qs;
        }
#endif
        std::abort();
    }
    U coarse(const IndexedGroup &ig,unsigned ls,unsigned rs,U center) const {
        if constexpr(2*guard+3>=mod) return ig.g.qs;
        unsigned hi=((center>>cut)+guard+1)%mod,lo=((center>>cut)-guard-2)%mod;
        U carry1=0,carry2=0,belowHi=0,belowLo=0;
        for(int i=0;i<width;++i) {
            U a=lp[ls][i],b=hp[rs][i],c=tp[ig.g.k][i];
            U ab=a^b,s=ab^carry1; carry1=(a&b)|(ab&carry1);
            U sc=s^c,bit=sc^carry2; carry2=(s&c)|(sc&carry2);
            belowLo=((lo>>i)&1) ? (~bit|belowLo) : (~bit&belowLo);
            belowHi=((hi>>i)&1) ? (~bit|belowHi) : (~bit&belowHi);
        }
        U ok=(lo<hi)?(belowHi&~belowLo):(belowHi|~belowLo);
        return ok&ig.g.qs;
    }
    void check(U base,unsigned k,unsigned q) {
        ++count.checks;
        U s=((base|(U(k^q)<<m)|(U(q)<<jm))^Ref::kSilver)&W::M;
        if(W::hit(s,target)) answers.push_back(s);
    }
    void range(const IndexedGroup &ig,unsigned ls,unsigned rs,unsigned dq,U center,U base) {
        unsigned sz=std::popcount(ig.g.qs);
        auto first=ig.order.begin()+(size_t(ls)*S+rs)*sz,last=first+sz;
        auto lower=[&](U tag) {
            return std::lower_bound(first,last,tag,[&](unsigned q,U key){return score(ls,rs,q,ig,dq)<key;});
        };
        auto feed=[&](auto a,auto b){for(;a!=b;++a) check(base,ig.g.k,*a);};
        if constexpr(W::error>=W::eff/2+1) {feed(first,last);return;}
        U a=(center-W::error)&W::eff,b=(center+W::error)&W::eff;
        auto left=lower(a), right=b==W::eff?last:lower(b+1);
        if(a<=b) feed(left,right);
        else { feed(first,right); feed(left,last); }
    }
    void tile(U base) {
        assert(!(base&fields)); ++count.tiles;
        U trans=(base+Ref::kGolden)&W::M;
        unsigned dp=(trans>>m)%B;
        std::array<Anchor,B> left;
        for(unsigned k=0;k<B;++k) left[k]=anchor(base,k);
        for(unsigned a=0;a<2;++a) {
            U pivot=((trans & ~(U(B-1)<<m))+(U(a)<<(m+Bits)))&W::M;
            unsigned dq=(pivot>>jm)%B;
            auto &pr=*std::find_if(profiles.begin(),profiles.end(),[&](auto& p){return p.p0==dp && p.q0==dq;});
            std::array<std::array<Anchor,B>,2> right;
            for(unsigned b=0;b<2;++b) {
                U out=((pivot & ~(U(B-1)<<jm))+(U(b)<<(jm+Bits)))&W::M;
                for(unsigned l=0;l<B;++l) {
                    auto an=anchor(out,l);
                    if(!sorted) an.sig=rebase(an.sig,dq-b*B);
                    right[b][l]=an;
                }
            }
            for(unsigned i:pr.byAlpha[a]) {
                auto &ig=pr.groups[i]; auto [k,l,aa,bb,qs]=ig.g;
                auto la=left[k],ra=right[bb][l];
                U center=(target.word(base^Ref::kSilver)-(W::lift+1)*la.base-W::lift*ra.base)&W::eff;
                ++count.groups;
                if(sorted) range(ig,la.sig,ra.sig,dq,center,base);
                else {
                    U z=packed ? packedMask(la.sig,ra.sig,k,center,qs) : coarse(ig,la.sig,ra.sig,center);
                    for(;z;z&=z-1) check(base,k,std::countr_zero(z));
                }
            }
        }
    }
};

std::mt19937_64 rng(0x70726f626533);
constexpr Coord axis{1,0};
template<int N,int Bits> void run(bool sorted,U limit,bool pair,Coord first,Coord second,bool simd=false) {
    using W=Word<N>; using X=Search<N,Bits>;
    U s=rng()&W::M;
    auto clock=std::chrono::steady_clock::now; auto start=clock();
    Target t=W::target(s,first,second,pair); X x(t,sorted,simd);
    auto prep=clock()-start, query=prep-prep, direct=query,fast=query;
    U fastHits=0;
    U planted=(s^Ref::kSilver)&W::M,base0=planted&~X::fields;
    U free=W::M&~(31|X::fields),offset=0;
    std::vector<U> expected;
    do {
        U base=base0^offset;
        auto ts=clock(); x.tile(base); auto searched=clock(); query+=searched-ts;
        for(int p=0;p<X::B;++p) for(int q=0;q<X::B;++q) {
            U seed=((base|(U(p)<<X::m)|(U(q)<<X::jm))^Ref::kSilver)&W::M;
            if(W::hit(seed,t)) expected.push_back(seed);
        }
        direct+=clock()-searched;
        if constexpr(N==64) if(!pair) {
            auto tick=clock();
            for(int p=0;p<X::B;++p) {
                U row=(base|(U(p)<<X::m))^Ref::kSilver;
                for(int q=0;q<X::B;++q)
                    fastHits+=(W::axisDecoration(row^(U(q)<<X::jm))==t.d1);
            }
            fast+=clock()-tick;
        }
        offset=(offset-free)&free;
    } while(offset && x.count.tiles<limit);
    std::sort(x.answers.begin(),x.answers.end()); std::sort(expected.begin(),expected.end());
    assert(x.answers==expected && std::binary_search(expected.begin(),expected.end(),s));
    if constexpr(N==64) if(!pair) assert(fastHits==expected.size());
    std::cout<<"search n="<<N<<" digit="<<Bits<<" method="<<(sorted?"sorted":simd?"packed16":"bitslice")
        <<" chunks="<<(pair?2:1)<<" candidates="<<x.count.tiles*X::B*X::B
        <<" tiles="<<x.count.tiles<<" probes="<<x.count.groups<<" records="<<x.count.records
        <<" checks="<<x.count.checks<<" matches="<<expected.size()<<" whole_lane="<<(!offset)<<" prep_ms="<<std::chrono::duration<double,std::milli>(prep).count()
        <<" query_ms="<<std::chrono::duration<double,std::milli>(query).count()
        <<" direct_ms="<<std::chrono::duration<double,std::milli>(direct).count()
        <<" specialized_axis_ms="<<std::chrono::duration<double,std::milli>(fast).count()<<"\n";
}
template<int N> void identities(unsigned trials) {
    using W=Word<N>;
    for(unsigned i=0;i<trials;++i) {
        U s=rng()&W::M,u=s^Ref::kSilver,x=W::product(u),y=W::product(u+Ref::kGolden);
        U l=x^(x>>W::c),h=y^(y>>W::c),r0=W::output(l,h);
        U known=(r0-l)&W::M; assert(((W::rot(known,N-W::r)-l)&W::M)==h);
        auto ab=W::ab(s); U lin=(W::lift+1)*x+W::lift*y;
        assert(W::near(ab.first,lin));
        auto p=W::target(s,{5,7},{2,3},true); assert(W::near(p.word(s),lin));
        W::next(l,h); U r1=W::output(l,h);
        U D=W::dec(s,axis,ab), A=(D^s)>>4;
        assert((A&mask(W::H))==((r1>>W::H)|1));
        assert((((A>>W::H)+(r1>>(N-1)))&mask(W::H-4))==((r0>>W::H)&mask(W::H-4)));
        // Reconstruct a leaked output bit at any offset, given lower seed bits.
        unsigned j=rng()%(W::H-4);
        U lower=(A>>W::H)&mask(j),carry=(lower+(r1>>(N-1)))>>j;
        assert((((r0>>(W::H+j))^(D>>(W::H+4+j))^carry^ (s>>(W::H+4+j)))&1)==0);
        if constexpr(N==64) {
            Ref ref; ref.xSetSeed(s);
            assert(ref.next64()==r0 && ref.next64()==r1);
            ref.xSetSeed(s); auto a=ref.nextLongJ()|1LL,b=ref.nextLongJ()|1LL;
            assert(ab.first==U(a) && ab.second==U(b));
            for(Coord loc:{axis,Coord{5,7},Coord{2,3},Coord{-81,40},Coord{16,-23}})
                assert(W::dec(s,loc,ab)==U((16LL*loc.x*a+16LL*loc.z*b)^int64_t(s)));
        }
    }
    std::cout<<"identity n="<<N<<" seeds="<<trials<<" error="<<W::error<<" modulus_bits="<<N-4<<"\n";
}
template<int N> unsigned chart(U s) {
    using W=Word<N>;
    U u=s^Ref::kSilver,x=W::product(u),y=W::product(u+Ref::kGolden);
    U l=x^(x>>W::c),h=y^(y>>W::c);
    auto window=[&](int t){
        U sum=(l+h)&W::M;
        U e=((l&mask(W::r))+(sum>>(N-W::r)))>>W::r;
        int k=t-W::r;
        U boundary=((l&mask(k))+(h&mask(k))+((l>>W::r)&mask(k))+e)>>k;
        U out=W::output(l,h);
        assert(((out>>t)&mask(N-t))==(((l>>k)+(h>>k)+(l>>t)+boundary)&mask(N-t)));
        return 3*e+boundary;
    };
    unsigned c=window(W::H); W::next(l,h); c=6*c+window(W::H+1);
    U r1=W::output(l,h); return ((2*c+(r1>>(N-1)))<<1)|(((r1>>(W::H+1))^(s>>5))&1);
}
// The decoder may receive all five carry/sign labels for free. Each witness forces
// two different one-way messages even with this pair-dependent side information.
template<int N> void communication(unsigned cut,unsigned rowBits,unsigned columns) {
    unsigned rows=1U<<rowBits; columns=std::min<U>(columns,U(1)<<(N-cut));
    U mult=(rng()|1),start=rng(), highMask=mask(N-cut);
    std::vector<uint8_t> labels(size_t(rows)*columns);
    for(unsigned i=0;i<rows;++i) for(unsigned j=0;j<columns;++j)
        labels[size_t(i)*columns+j]=chart<N>((((start+j*mult)&highMask)<<cut)|(U(i)<<5)|8);
    U conflicts=0;
    unsigned needed=0;
    std::vector<bool> clique(rows,true);
    for(unsigned i=0;i<rows;++i) for(unsigned k=0;k<i;++k) {
        auto a=labels.data()+size_t(i)*columns, b=labels.data()+size_t(k)*columns;
        unsigned j=0; while(j<columns && (a[j]^b[j])!=1) ++j;
        conflicts+=j<columns;
        if(j<columns) needed=std::max(needed,j+1);
        else if(clique[k]) clique[i]=false;
    }
    std::cout<<"communication n="<<N<<" cut="<<cut<<" rowbits="<<rowBits
        <<" clique="<<std::count(clique.begin(),clique.end(),true)<<" distinguished="<<conflicts<<"/"<<U(rows)*(rows-1)/2<<" columns="<<columns<<" used="<<needed<<"\n";
    assert(std::count(clique.begin(),clique.end(),true)>rows/2);
}
void nativeDifferentials() {
    using W=Word<64>;
    constexpr U flip=(U(1)<<29)|(U(1)<<59);
    U observed=0;
    for(unsigned i=0;i<200000;++i) {
        U u=rng()&~(U(1)<<59),v=u+Ref::kGolden;
        if((v^( (u^flip)+Ref::kGolden))!=flip || ((u^v)&flip)) continue;
        for(U z:{u,v}) {
            U pre=(z^(z>>30))*Ref::kMix1,t=pre>>59,d=(pre>>32)&31;
            U t1=(t+Ref::kMix1)%32;
            U delta=Ref::kMix2*(((t1-t)<<59)+(((d^t1)-(d^t))<<32));
            assert(((W::product(z^flip)-W::product(z))&W::eff)==(delta&W::eff));
            Ref ref; ref.xSetSeed(z^Ref::kSilver);
            U x=W::product(z); assert(ref.lo==(x^(x>>31)));
        }
        ++observed;
    }
    std::cout<<"native compensated pairs from reference samples="<<observed<<"/200000\n";
}
void stateFibers() {
    using W=Word<12>; constexpr unsigned bins=1<<(12-5);
    std::array<unsigned,bins> counts{}; std::array<unsigned,4> raw0{};
    for(unsigned i=0;i<=W::M;++i) for(unsigned j=0;j<=W::M;++j) {
        U l=i,h=j,r0=W::output(l,h); W::next(l,h); U q=W::output(l,h)>>6;
        U packed=((r0&~mask(6))+(q|1)-((q>>5)<<6))&W::eff;
        ++counts[packed>>1]; ++raw0[(r0>>6)&3];
    }
    U sum=0;for(auto c:counts) sum+=c;
    assert(sum==(U(1)<<24)); for(auto c:raw0) assert(c==1U<<22);
    auto [lo,hi]=std::minmax_element(counts.begin(),counts.end());
    std::cout<<"relaxed n=12 bins=128 min="<<*lo<<" max="<<*hi<<" mean="<<sum/bins<<"\n";
}
// Tile indices concatenate the free raw-u bits in increasing order.
int solve(int argc,char **argv) {
    if(argc!=5 && argc!=10) {
        std::cerr<<"axis solve D START COUNT [X1 Z1 D2 X2 Z2]\n"; return 2;
    }
    using W=Word<64>; using X=Search<64,6>;
    U d1=std::stoull(argv[2]),start=std::stoull(argv[3]),count=std::stoull(argv[4]),d2=0;
    constexpr U tileCount=U(1)<<47;
    if(start>tileCount || count>tileCount-start) return 2;
    bool both=argc==10;
    Coord f=axis,z{0,0};
    if(both) {
        f={std::stoi(argv[5]),std::stoi(argv[6])};d2=std::stoull(argv[7]);
        z={std::stoi(argv[8]),std::stoi(argv[9])};
        if(!((U(f.x)*z.z-U(f.z)*z.x)&1)) return 2;
    }
    U residue=(d1^(16*(U(f.x)+f.z)))&31;
    if(both && ((d2^(16*(U(z.x)+z.z)))&31)!=residue) return 0;
    Target t=W::observed(d1,d2,f,z,both);
#ifdef __AVX512BW__
    constexpr bool packed=true;
#else
    constexpr bool packed=false;
#endif
    X x(t,false,packed);
    constexpr U free=~(X::fields|31);
    U offset=0,idx=start;
    for(U b=free;b;b&=b-1,idx>>=1) if(idx&1) offset|=b&-b;
    for(U i=0;i<count;++i) { x.tile(offset|((residue^Ref::kSilver)&31));offset=(offset-free)&free; }
    for(U s:x.answers) std::cout<<s<<"\n";
    return 0;
}
int main(int argc,char **argv) {
    std::string mode=argc>1?argv[1]:"quick";
    if(mode=="solve") return solve(argc,argv);
    if(mode=="quick"){
        identities<16>(10000);identities<20>(10000);identities<24>(10000);
        identities<28>(10000);identities<32>(10000);identities<64>(100000);
        nativeDifferentials();stateFibers();
        run<16,2>(true,~U(0),false,axis,{0,0});
        run<16,2>(false,~U(0),true,{5,7},{2,3});
    } else if(mode=="scaled") {
        for(bool pair:{false,true}) {
            auto f=pair?Coord{-81,40}:axis; Coord z{16,-23};
            run<16,2>(true,~U(0),pair,f,z);
            run<20,2>(true,~U(0),pair,f,z);
            run<24,2>(true,~U(0),pair,f,z);
            run<28,2>(true,~U(0),pair,f,z);
            run<32,2>(true,~U(0),pair,f,z);
        }
    } else if(mode=="scaled-batch") {
        for(bool pair:{false,true}) {
            auto f=pair?Coord{-81,40}:axis; Coord z{16,-23};
            run<16,3>(false,~U(0),pair,f,z);
            run<20,3>(false,~U(0),pair,f,z);
            run<24,4>(false,~U(0),pair,f,z);
            run<28,5>(false,~U(0),pair,f,z);
            run<32,6>(false,~U(0),pair,f,z);
        }
    } else if(mode=="native") {
        for(bool pair:{false,true}) {
            Coord f=pair?Coord{5,7}:axis,z{2,3};
            run<64,1>(true,16384,pair,f,z);
            run<64,6>(false,1024,pair,f,z);
        }
    } else if(mode=="packed") {
#ifdef __AVX512BW__
        for(unsigned draw=0;draw<4;++draw) {
            run<64,6>(false,8192,false,axis,{0,0},true);
            run<64,6>(false,2048,true,{-81,40},{16,-23},true);
        }
#else
        return 2;
#endif
    } else if(mode=="communication") {
        communication<16>(8,3,256); communication<20>(10,5,1024);
        communication<24>(12,7,2048); communication<28>(14,9,2048);
        communication<32>(16,11,2048); communication<64>(16,11,2048);
        communication<64>(32,11,2048);
    } else return 2;
}
