#include "kernel.cuh"
#include "registers.cuh"
#include "wave.cuh"
#include "extra.cuh"
#include "grouped.cuh"
#include "collect.cuh"
#include "shared.cuh"
#include "high.cuh"
#include <iostream>
#include <tuple>
#include "matrix.hpp"
struct Spec {int l,h,n,b;char type;};
Spec spec(const std::string& method){
 if(method=="general")return {8,0,0,0,'g'};
 if(method.size()!=5)throw std::runtime_error("method example w5535");
 Spec s{method[1]-'0',method[2]-'0',method[3]-'0',method[4]-'0',method[0]};
 if(s.l<5||s.l>8||s.h<5||s.h>8)throw std::runtime_error("invalid rectangle");
 return s;
}
Basis chart(const Basis& orig,Spec& s){
 if(s.type=='g')return orig;
 if(s.l==s.h){Split g(64,s.l,orig);if(!g.shared)return g.axes;}
 else{
  Basis axes;Pivots ordered;int used=0;
  for(bool low:{false,true}){int k=low?s.h:s.l;Pivots image;int count=0;
   for(int i=0;i<64&&count<k;i++){U coeff=1ull<<i,dummy=0;
    if(!image.insert((low?orig[i].l:orig[i].h)&mask(64-k),coeff)){
     if(!ordered.insert(coeff,dummy))break;
     axes[used++]=at(orig,coeff);count++;
    }
   }
  }
  if(used==s.l+s.h){for(int i=0;i<64;i++){U dummy=0;if(ordered.insert(1ull<<i,dummy))axes[used++]=orig[i];}return axes;}
 }
 s=spec("general");return orig;
}
struct Device{
 Tables* tab;Output* out;int sm;Spec s;
 Device(const Basis& basis,Spec spec):s(spec){
  setupCarry();Tables t{};int inner=s.l+s.h;
  for(int i=0;i<(1<<s.l);i++)t.p[i]=at(basis,i);
  for(int i=0;i<(1<<s.h);i++)t.q[i]=at(basis,U(i)<<s.l);
  if(std::string("GHIJKLMNOPQRSTUVWXYZ").find(s.type)!=std::string::npos && s.type!='M'){
   int k=std::max(s.l,s.h);unsigned sel=(1u<<std::max(1,k-5))-1;
   auto key=[&](U v){return (v>>(64-k))&sel;};
   std::stable_sort(t.p,t.p+(1<<s.l),[&](Pair a,Pair b){return key(a.h)<key(b.h);});
   std::stable_sort(t.q,t.q+(1<<s.h),[&](Pair a,Pair b){return key(a.l)<key(b.l);});
   for(int i=0;i<(1<<s.l);i+=32)if(key(t.p[i].h)!=key(t.p[i+31].h))throw std::runtime_error("unequal column group");
   for(int i=0;i<(1<<s.h);i+=32)if(key(t.q[i].l)!=key(t.q[i+31].l))throw std::runtime_error("unequal row group");
  }
  for(int j=0;j<8;j++)for(int i=1;i<256;i++){int col=inner+8*j+std::countr_zero(unsigned(i));t.outer[j][i]=t.outer[j][i&(i-1)]^(col<64?basis[col]:Pair{});}
  CK(cudaMemcpyToSymbol(localBase,t.outer[0],64*sizeof(Pair)));
  CK(cudaMemcpyToSymbol(axesDev,basis.data()+inner,(64-inner)*sizeof(Pair)));
  CK(cudaMalloc(&tab,sizeof(t)));CK(cudaMalloc(&out,sizeof(Output)));CK(cudaMemcpy(tab,&t,sizeof(t),cudaMemcpyHostToDevice));
  cudaDeviceProp p;CK(cudaGetDeviceProperties(&p,0));sm=p.multiProcessorCount;
 }
 ~Device(){CK(cudaFree(out));CK(cudaFree(tab));}
 void clear(){CK(cudaMemset(out,0,sizeof(Output)));}
 Output result(){Output r;CK(cudaMemcpy(&r,out,sizeof(r),cudaMemcpyDeviceToHost));return r;}
 void launch(Pair org,U tiles,int block,int bp){
 int grid=sm*bp;
 #define W(L,H,N,B,M,C,Q,T) if(s.l==L&&s.h==H&&s.n==N&&s.b==B&&s.type==T)wave<L,H,N,B,M,C,Q><<<grid,block>>>(tab,org,tiles,out);else
 #define COL(L,H,N,G,S,C,M,T) if(s.l==L&&s.h==H&&s.n==N&&s.type==T)collect<L,H,N,G,S,C,M><<<grid,block>>>(tab,org,tiles,out);else
 #define COLL(L,H,N) COL(L,H,N,1,0,0,0,'o') COL(L,H,N,1,1,0,0,'p') COL(L,H,N,1,2,0,0,'q') COL(L,H,N,2,0,0,0,'t')
 COLL(6,6,3) COLL(6,6,4) COLL(6,7,3) COLL(7,6,3) 
 COL(6,6,3,2,1,0,0,'u') COL(6,6,3,2,2,0,0,'v')
 COL(6,6,3,2,1,1,0,'y') COL(6,6,3,2,1,0,1,'z')
 #define DUAL(L,H,N) COL(L,H,N,1,0,0,3,'D') COL(L,H,N,2,0,0,3,'E') COL(L,H,N,2,0,1,3,'F')
 DUAL(5,5,2) DUAL(6,6,2) DUAL(6,6,3) DUAL(6,7,2) DUAL(6,7,3) DUAL(7,6,2) DUAL(7,6,3) DUAL(7,7,2) DUAL(7,7,3) DUAL(8,6,3) DUAL(8,8,2)
 #define GRP(L,H,N) COL(L,H,N,1,0,0,4,'G') COL(L,H,N,2,0,0,4,'H') COL(L,H,N,1,1,0,4,'I') COL(L,H,N,2,0,1,4,'J')
 GRP(6,6,2) GRP(6,6,3) GRP(6,6,4) GRP(6,7,2) GRP(6,7,3) GRP(7,6,2) GRP(7,6,3) GRP(7,7,2) GRP(7,7,3) GRP(7,7,4) GRP(8,6,3) GRP(8,8,3)
 #define SH(L,H,N,S,C,T) if(s.l==L&&s.h==H&&s.n==N&&s.type==T)sharedGroup<L,H,N,S,C><<<grid,1<<(L>H?L:H)>>>(tab,org,tiles,out);else
 #define SHS(L,H,N) SH(L,H,N,0,0,'K') SH(L,H,N,1,0,'L')
 SHS(6,6,2) SHS(6,6,3) SHS(6,7,3) SHS(7,6,3) SHS(7,7,2) SHS(7,7,3) SHS(7,7,4) SHS(8,6,3) SHS(8,8,3)
 #define HIGH(L,H,N,D,B,S,T) if(s.l==L&&s.h==H&&s.n==N&&s.type==T)highKernel<L,H,N,D,B,S><<<grid,1<<(L>H?L:H)>>>(tab,org,tiles,out);else
 #define TOP(L,H,N,D) HIGH(L,H,N,D,32,0,'N') HIGH(L,H,N,D,32,1,'O') HIGH(L,H,N,D,24,1,'P') HIGH(L,H,N,D,16,1,'Q')
 TOP(6,6,2,2) TOP(6,6,3,2) TOP(6,7,3,3) TOP(7,6,3,3) TOP(7,7,2,3) TOP(7,7,3,3) TOP(7,7,4,3) TOP(8,6,3,4) TOP(8,8,2,4) TOP(8,8,3,4)
 #define GEOM(L,H,N) W(L,H,N,5,0,1,0,'a') W(L,H,N,5,0,3,0,'b') W(L,H,N,5,1,1,0,'c') W(L,H,N,5,2,1,0,'d')
 GEOM(5,5,2) GEOM(5,5,3) GEOM(6,6,2) GEOM(6,6,3) GEOM(7,7,2) GEOM(7,7,3)
 GEOM(8,8,2) GEOM(8,8,3) GEOM(6,7,2) GEOM(6,7,3) GEOM(7,6,2) GEOM(7,6,3) GEOM(8,6,2) GEOM(8,6,3)
 W(6,6,3,5,0,2,0,'e') W(6,6,3,5,0,0,0,'w') W(6,6,3,5,2,0,0,'n') W(6,6,3,5,1,0,0,'r')
 W(6,6,3,4,0,1,0,'a') W(6,6,3,5,2,3,1,'j')
 #define R(K,N) if(s.l==K&&s.h==K&&s.n==N&&s.type=='C')registerQueue<K,N,3,false><<<grid,block>>>(tab,org,tiles,out);else
 R(5,3) R(6,3) R(6,4)
 if(s.type=='g')genericKernel<<<grid,block>>>(tab,org,tiles,out);
 else throw std::runtime_error("unbuilt method");
 CK(cudaGetLastError());
 }
};
#include "cli.inc"
#include "audit.cuh"
