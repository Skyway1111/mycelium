#define INDEX_LIBRARY
#include "verify_join.cpp"
// Force the continuation even on a single planted hit, across random native tiles.
int main(){
    constexpr int B=6;using W=Join<64,B>;std::mt19937_64 rng(0xec11);
    for(int z:{0,7}){
        int x=z?5:1;W model(0,x,z);
        for(int t=0;t<1024;t++){
            U base=rng()&~W::fields,tr=base+Ref::kGolden;W::Planes o2{};
            int p=rng()%64,q=rng()%64,dp=(tr>>W::m)%64,a=(p+dp)/64;
            U pivot=(tr&~(U(63)<<W::m))+(U(a)<<(W::m+B));
            int dq=(pivot>>W::j)%64,b=(q+dq)/64;
            U side=(pivot&~(U(63)<<W::j))+(U(b)<<(W::j+B));
            int k=p^q,ll=((p+dp)^(q+dq))%64;
            auto lhs=model.mixed(W::anchor(base,k,0));
            auto rhs=model.mixed(W::anchor(side,ll,dq-b*64));auto o0=W::output(lhs,rhs);
            if(z){auto l=lhs,h=rhs;W::step(l,h);W::step(l,h);o2=W::output(l,h);}
            auto w=[&](int v){return (base|(U(k^v)<<W::m)|(U(v)<<W::j))^Ref::kSilver;};
            U d=W::reference(w(q),x,z),members=0;
            for(auto row:model.charts.at({dp,dq,a}))if(row.k==unsigned(k)&&row.l==unsigned(ll)&&row.carry==b)members=row.members;
            U expected=0;
            for(int v=0;v<64;v++)if(((members>>v)&1) && W::reference(w(v),x,z)==d)expected|=U(1)<<v;
            assert(expected && model.exactMask(lhs,rhs,o0,o2,base^Ref::kSilver^d,k,members)==expected);
        }
        printf("%d,%d native exact continuations 1024/1024\n",x,z);
    }
}
