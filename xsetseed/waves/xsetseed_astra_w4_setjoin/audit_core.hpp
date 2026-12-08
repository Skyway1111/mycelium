#pragma once
#include "../xsetseed_astra_w2_invgraph/common.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

using S = __int128_t;
using Counts = std::vector<U>;

struct Interval { S lo=0, hi=0; };
struct Anchor {
    U base, a1, a2;
    std::vector<Interval> intervals;
};
struct Center { U value; int x, y; };
struct Work {
    U anchors=0, pairs=0, coarse=0, directions=0, lookups=0, centers=0;
    U hull=0, coupled=0, full=0, leaves=0, dp_steps=0;
    Counts passes;
};

// A state records subtraction borrows for the top word and both lower windows.
struct Borrows {
    unsigned char next[2][128][256]{};
    Borrows() {
        for (int full=0; full<2; ++full) for (int key=0; key<128; ++key) {
            int a=key>>3, desired=key&7;
            auto& table=next[full][key];
            for (int state=0; state<8; ++state) for (int h=0; h<2; ++h) for (int l=0; l<2; ++l) {
                int hi=h*7 ^ ((a>>2)&3), lo=l*7 ^ (a&3);
                if (((hi^lo^state^desired)&(full?7:3))!=0) continue;
                int borrow=((~hi&(lo|state))|(lo&state))&7;
                table[1<<state]|=1<<borrow;
            }
            for (int mask=1; mask<256; ++mask)
                table[mask]=table[mask&(mask-1)]|table[mask&-mask];
        }
    }
    bool accepts(const Anchor& h,const Anchor& l,int x,int y,U top,int k,bool full,U& steps) const {
        int active=1;
        for (int r=0;r<k && active;++r) {
            int a=(((h.a1>>r)&1)<<3)|(((h.a2>>r)&1)<<2)|(((l.a1>>r)&1)<<1)|((l.a2>>r)&1);
            int out=(((top>>r)&1)<<2)|(((U(x)>>r)&1)<<1)|((U(y)>>r)&1);
            active=next[full][8*a+out][active];
            ++steps;
        }
        int signs=(int(x<0)<<1)|int(y<0);
        return active & ((1<<signs)|(1<<(signs+4)));
    }
};

struct Audit {
    Model f;
    const int k, bits, s1, s2, d;
    const U mm, W, c1, c2, clear;
    std::vector<U> qs;
    std::vector<Center> centers;
    Borrows dp;
    Work work;
    Audit(int n,int k_,const std::string& phases): f(n), k(k_), bits(n-k), s1(bits-f.b), s2(bits-2*f.b),
        d(mask(k)),mm(mask(bits)),W(2*((1ull<<(n-f.a))-1)),c1(I1<<s1),c2(I1<<s2),
        clear(mm & ~(U(d)<<s1) & ~(U(d)<<s2)) {
        std::ifstream in(phases);
        for (std::string line;std::getline(in,line);) {
            std::istringstream row(line); int a,b; U q;
            if (row>>a>>b && a==n && b==k) while (row>>q) qs.push_back(q);
        }
        if (qs.size()<3) throw std::runtime_error("missing projected directions");
        work.passes.resize(qs.size());
        for (int x=-d;x<=d;++x) for (int y=-d;y<=d;++y)
            centers.push_back({(c1*U(x)+c2*U(y))&mm,x,y});
        std::sort(centers.begin(),centers.end(),[](auto a,auto b){return a.value<b.value;});
    }
    S lift(U v) const {v&=mm;return v>mm/2 ? S(v)-mm-1 : S(v);}
    Anchor anchor(U word) {
        U y=f.unshift((word*I2)&mm,f.b);
        return window_anchor(I1*(y&clear),(y>>s1)&U(d),(y>>s2)&U(d));
    }
    Anchor window_anchor(U base,U a1,U a2) {
        Anchor a{base,a1,a2,{}};
        U gamma=a.a1^a.a2;
        for (size_t j=0;j<qs.size();++j) {
            U q=qs[j];
            S e1=lift(q*c1),e2=lift(q*c2);
            S baseline=e2*gamma;
            Interval v{baseline,baseline};
            for (int r=0;r<k;++r) {
                bool minus=(gamma>>r)&1;
                S step=j<3 ? (e1+(minus?-e2:e2))*(S(1)<<r)
                           : lift((q*(minus?c1-c2:c1+c2))<<r);
                if (step<0) v.lo+=step; else v.hi+=step;
            }
            a.intervals.push_back(v);
        }
        ++work.anchors;
        return a;
    }
    bool projections(const Anchor& h,const Anchor& l,U v) {
        bool coarse=false;
        for (size_t j=0;j<qs.size();++j) {
            ++work.directions;
            S radius=S(qs[j])*W;
            auto hi=h.intervals[j],lo=l.intervals[j];
            S left=S((v*qs[j])&mm)+hi.lo-lo.hi-radius;
            S width=hi.hi-hi.lo+lo.hi-lo.lo+2*radius;
            if (S(U(-left)&mm)>width) break;
            ++work.passes[j];
            if (j==2) coarse=true;
        }
        return coarse;
    }
    // Check the exact discrete hull, the digit set modulo m, and full top-word completions.
    bool screen(const Anchor& h,const Anchor& l) {
        ++work.pairs;
        U v=h.base-l.base-G;
        if (!projections(h,l,v)) return false;
        ++work.coarse;
        auto gamma_h=int(h.a1^h.a2), gamma_l=int(l.a1^l.a2);
        bool hull=false, coupled=false, full=false;
        auto visit=[&](const Center& c) {
            ++work.centers;
            int p=c.x+c.y-gamma_h+gamma_l, q=c.x-c.y+gamma_h-gamma_l;
            if (p < -2*(d-gamma_l) || p>2*(d-gamma_h) || q < -2*gamma_l || q>2*gamma_h) return;
            hull=true;
            if (!dp.accepts(h,l,c.x,c.y,0,k,false,work.dp_steps)) return;
            coupled=true;
            U raw=v+c1*U(c.x)+c2*U(c.y);
            // Each admissible signed residual specifies one top difference mod 2^k.
            // The loop also handles W >= m/2 at small widths.
            U len=2*W, step=mm+1;
            for (U off=(raw+W)&mm;off<=len;off+=step) {
                U err=off-W, top=(((err-raw)>>bits)*K1)&d;
                if (dp.accepts(h,l,c.x,c.y,top,k,true,work.dp_steps)) {full=true;return;}
                if (step>len-off) break;
            }
        };
        auto range=[&](U lo,U hi) {
            ++work.lookups;
            auto iter=std::lower_bound(centers.begin(),centers.end(),lo,[](auto& a,U x){return a.value<x;});
            for (;iter!=centers.end() && iter->value<=hi && !full;++iter) visit(*iter);
        };
        U lo=(-v-W)&mm,hi=(-v+W)&mm;
        if (2*W>=mm) range(0,mm);
        else if (lo<=hi) range(lo,hi);
        else {range(lo,mm);if (!full) range(0,hi);}
        work.hull+=hull; work.coupled+=coupled; work.full+=full;
        return full;
    }
};

