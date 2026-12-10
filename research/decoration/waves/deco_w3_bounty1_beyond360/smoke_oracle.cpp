#include <algorithm>
#include <cstdio>
#include <cstdint>
#define main upstream_main
#include "../../ref/worldtodecoration.cpp"
#undef main
using U=uint64_t;using Ref=Xoroshiro128PlusPlus;
constexpr U mask(int n){return (U(1)<<n)-1;}
U forward(U w,int x,int z){Ref rng;rng.xSetSeed(w);U a=U(rng.nextLongJ())|1,b=U(rng.nextLongJ())|1;return w^(16*(x*a+z*b));}
U rank(U w,int b){int m=30-b,j=60-b;U u=w^Ref::kSilver;
    U packed=(w&mask(m))|((w&(mask(j)^mask(m+b)))>>b)|((w&~mask(j+b))>>(2*b));
    return ((packed>>5)<<(2*b))|(((u>>j)&mask(b))<<b)|((u>>m)&mask(b));}
void test(int b,U planted,U n,U start,int x,int z,bool join=false){
    U d=forward(planted,x,z);int f=(x==1048576)?25:5;U res=(d^(16*(x+z)))&mask(f);
    if(join)printf("join %llu 0 256\n",(unsigned long long)d);
    else printf("case %d %d %d %llu %llu %llu\n",b,x,z,(unsigned long long)d,(unsigned long long)start,(unsigned long long)n);
    int m=30-b,j=60-b;U variable=(mask(b)<<m)|(mask(b)<<j);
    for(U i=start;i<start+n;i++){
        U w=i<<f|res;
        if(z||join){
            U u=0;int shift=0;
            // Deposit the ordinal's upper bits one field at a time in world coordinates.
            U packed=((i>>(2*b))<<f)|res;
            for(auto len:{m,j-m-b,64-j-b}){
                u|=(packed&mask(len))<<shift;packed>>=len;shift+=len+b;
            }
            U field=((i&mask(b))<<m)|(((i>>b)&mask(b))<<j);
            w=u|(field^(Ref::kSilver&variable));
        }
        if(forward(w,x,z)==d)printf("seed %llu\n",(unsigned long long)w);
    }
}
int main(int argc,char**){
    if(argc>1){
        test(7,1000,U(1)<<28,0,5,7);
        U raw=1234567,g=Ref::kGolden;raw|=(mask(23)-(((raw+g)>>30)&mask(23)))<<30;
        U w=(raw|(U(127)<<53))^Ref::kSilver;
        test(7,w,U(1)<<14,rank(w,7)&~mask(14),5,7);return 0;
    }
    U t=0x8fc792aeb14379a8ull;
    test(7,1000,U(1)<<28,0,5,7);
    test(8,t,U(1)<<28,rank(t,8)&~mask(28),5,7);
    test(5,~U(0),1<<21,rank(~U(0),5)&~mask(21),5,7);
    test(6,t,65599,rank(t,6)-3217,5,7);
    test(7,1000,1<<18,0,1048576,0);
    test(7,1000,1<<18,(13679534927396209640ull>>25)&~mask(18),1048576,0);
    test(6,1000,256*4096,0,1,0,true);
}
