// Upper 32 bits of the normalized target contain the high Java words plus
// the carry from the signed low words. Each endpoint includes that carry.
template<int Mode> H constexpr int targetShift() {
    if constexpr(Mode>=46) return 32;
    if constexpr(Mode>=40) return Mode==43?49:Mode==42?33:Mode==44?32:34;
    return Mode>=29 && Mode<=34?32:0;
}
D W roughWord(State s) { return W(s.l)+W(s.h)+(W(s.l>>32)<<15); }
D W wordFloor(State s) { return W(s.l>>15)+W(s.h>>15)+W(s.l>>32); }
template<int Mode> D U second(U y) {
    U v=y^(y>>27);
    W lo=W(v),hi=W(v>>32);
    if constexpr(Mode==51) {
        W cross=hi*W(M2)+lo*W(M2>>32), upper;
        asm("mad.hi.u32 %0,%1,%2,%3;" : "=r"(upper) : "r"(lo),"n"(W(M2)),"r"(cross));
        return (U(upper)<<32)|W(lo*W(M2));
    } else if constexpr(Mode==52) {
        W cross=hi*W(M2)+lo*W(M2>>32);
        U base=U(cross)<<32,result;
        asm("mad.wide.u32 %0,%1,%2,%3;" : "=l"(result) : "r"(lo),"n"(W(M2)),"l"(base));
        return result;
    } else return v*M2;
}
template<int M> D W distance(U z0,U z1,W target,Params p) {
    State init{z0^(z0>>31),z1^(z1>>31)};
    if constexpr(M==22 || M==23) {
        State a=fusedStep(init);
        W approx=M==22?partial(a):nextPartial(fusedStep(a));
        return (approx-((target-p.ax-p.az)*p.unit<<15)+1)&p.span;
    }
    if constexpr(M==29) return (roughWord(init)*p.ax-(target<<15)+p.negBias)&p.hmask;
    if constexpr(M==33) return (roughWord(fusedStep(fusedStep(init)))*p.az-(target<<15)+p.negBias)&p.hmask;
    if constexpr(M==32) return (upper(init)*p.ax+upper(fusedStep(fusedStep(init)))*p.az-target+p.negBias)&p.hmask;
    if constexpr(M>=53 && M<=61) {
        State a=fusedStep(init);
        State b=fusedStep(a);
        W av,bv;
        if constexpr(M==53 || M==54 || M==55) {
            av=partial(init);
            bv=M==53?roughWord(b):M==54?partial(b):nextPartial(a);
        } else if constexpr(M==56 || M==57) {
            auto forced=[](State w){
                W result;
                asm("mad.lo.u32 %0,%1,32768,%2;" : "=r"(result):"r"(W(w.l>>32)),"r"(W(w.l)));
                return result+W(w.h);
            };
            av=forced(init); bv=M==56?forced(b):roughWord(b);
        } else if constexpr(M==58 || M==59) {
            av=(W(init.l)+W(init.h))*4+W(rot(init.l,49));
            bv=M==58?(W(b.l)+W(b.h))*4+W(rot(b.l,49)):roughWord(b)*4;
        } else {
            av=partial(init); bv=nextPartial(a);
            if constexpr(M==60) return av*5+bv*7-(target<<15)+p.negBias;
        }
        return av*p.ax+bv*p.az-(target<<((M==58 || M==59)?17:15))+p.negBias;
    }
    State b=fusedStep(fusedStep(init));
    auto word=[](State s){
        if constexpr(M==46 || M==50) return W((s.l+s.h)>>15)+W(s.l>>32);
        if constexpr(M==47) return (W(s.l)>>15)+(W(s.h)>>15)+((W(s.l>>32)+W(s.h>>32))<<17)+W(s.l>>32);
        return roughWord(s);
    };
    W want=(M==48 || M==49 || M>=51)?target<<15:target;
    W d=word(init)*p.ax+word(b)*p.az-want+p.negBias;
    if constexpr(M==49 || M>=51) return d;  // full 32-bit modulus, f <= 16
    return d&p.hmask;
}
template<int Mode> D bool screen(U z0,U z1,W target,Params p) {
    U l=z0^(z0>>31), h=z1^(z1>>31);
    State init{l,h};
    if constexpr(Mode==22 || Mode==23) {
        State a=fusedStep(init);
        W approx=Mode==22?partial(a):nextPartial(fusedStep(a));
        W want=(target-p.ax-p.az)*p.unit<<15;
        return ((approx-want+1)&p.span)<=65536;
    }
    if constexpr(Mode>=46) return distance<Mode>(z0,z1,target,p)<=p.span;
    if constexpr(Mode>=40 && Mode<=45) {
        State a=fusedStep(init);
        U t=a.l^a.h;
        W lo=W(t),hi=W(t>>32), ah=W(a.l>>32);
        W av,bv;
        if constexpr(Mode==40 || Mode==41 || Mode==45) {
            av=(W(l)>>17)+(W(h)>>17)+(W(l>>32)>>2);
            W wl=xor3(ah,lo>>17,lo<<4);
            W wh=xor3(ah>>17,hi>>2,lo>>13);
            W rh=Mode==41?hi>>21:(hi>>21)|(lo<<11);
            bv=wl+wh+rh;
        } else if constexpr(Mode==42) {
            av=(W(l)>>16)+(W(h)>>16)+(W(l>>32)>>1);
            W wl=xor3(ah<<1,lo>>16,lo<<5);  // drops bit 31 of a.l
            W wh=xor3(ah>>16,hi>>1,lo>>12);
            bv=wl+wh+((hi>>20)|(lo<<12));
        } else if constexpr(Mode==43) {
            av=W(l>>32)+W(h>>32)+(W(l>>32)>>17);
            W sh=xor3(W(rot(a.l,49)>>32),hi,W(t>>11));
            bv=sh+(sh>>17)+W(rot(t,28)>>32);
        } else {
            av=wordFloor(init);
            W wl=xor3(W(rot(a.l,49)>>15),W(t>>15),lo<<6);
            W wh=xor3(W(rot(a.l,49)>>32),hi,W(t>>11));
            bv=wl+wh+W(rot(t,28)>>15);
        }
        return ((av*p.ax+bv*p.az-target+p.negBias)&p.hmask)<=p.span;
    }
    if constexpr(Mode==34) {
        U both=z0^z1, t=both^(both>>31);
        U r=rot(l,49),v=t<<21;
        State a{(U(xor3(r>>32,t>>32,v>>32))<<32)|xor3(r,t,v),rot(t,28)};
        State b=fusedStep(a);
        W diff=roughWord(init)*p.ax+roughWord(b)*p.az-(target<<15)+p.negBias;
        return (diff&p.hmask)<=p.span;
    }
    if constexpr(Mode==35 || Mode==36 || Mode==37) {
        State a=fusedStep(init);
        State b=fusedStep(fusedStep(a));
        W t=(target-p.ax-p.az)<<15;
        W pa=Mode==37?partial(a):roughWord(a),pb=Mode==37?nextPartial(fusedStep(a)):roughWord(b);
        return pa*p.fx+pb*p.fz-t*p.unit+p.negBias<=p.span;
    }
    W a=0,b=0;
    if constexpr(Mode!=33) {
        if constexpr(Mode==31) a=wordFloor(init);
        else if constexpr(Mode==32) a=upper(init);
        else a=roughWord(init);
    }
    if constexpr(Mode!=29) {
        State s=fusedStep(fusedStep(init));
        if constexpr(Mode==31) b=wordFloor(s);
        else if constexpr(Mode==32) b=upper(s);
        else b=roughWord(s);
    }
    W adjusted=(Mode==31 || Mode==32) ? target : target<<15;
    return ((a*p.ax+b*p.az-adjusted+p.negBias)&p.hmask)<=p.span;
}
template<int Mode> D bool fromProducts(U y0,U y1,W target,Params p) {
    return screen<Mode>(second<Mode>(y0),second<Mode>(y1),target,p);
}
