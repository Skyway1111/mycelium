// Search high-window xor differentials by exact signed-digit feasibility.
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
using U=uint64_t;
constexpr U G=0x9e3779b97f4a7c15ULL,K=0xbf58476d1ce4e5b9ULL;
int main(int argc,char**argv){
 int k=argc>1?atoi(argv[1]):16,weight=argc>2?atoi(argv[2]):5;
 U I=1;for(int i=0;i<6;++i)I*=2-K*I;
 const int t=64-k,m=t-27,d=54-t;const U W=(U(1)<<35)-2, P=U(1)<<k,km=P-1;
 if(k<10||k>25)return 2;
 const U hbit=U(1)<<t;
 int best=99;
 for(U z=1;z<P;++z){int pop=std::popcount(z);if(pop>weight)continue;
   const U lowz=z>>d;
   for(U p=z;;p=(p-1)&z){U dm=(z-2*p)<<m;
     for(U q=lowz;;q=(q-1)&lowz){U db=lowz-2*q;
       U base=I*(dm+db);U near=G-base;
       U top=((near+(hbit>>1))>>t)*K&km;
       if(((top^z)&1)==0){U bits=((z-top)&km)>>1;
         if((bits&~z)==0 || ((bits+(P>>1))&~z)==0){
          U D=base+I*(top<<t);if((D-G+W)<=2*W){
          int score=2*pop+std::popcount(lowz)-int((z>>(k-1))&1);
          if(score<best){best=score;std::cout<<k<<" "<<std::hex<<z<<" "<<p<<" "<<q<<" "<<top<<" "<<D<<std::dec<<" "<<score<<"\n"<<std::flush;}
         }}
       }
       if(!q)break;
     }
     if(!p)break;
   }
 }
}
