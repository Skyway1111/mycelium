#include "kernel.cuh"
#include "packed.cuh"
#include "lane.cuh"
#include "registers.cuh"
#include "fast.cuh"
#include "bigbins.cuh"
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
  Tables t{};int inner=s.l+s.h;
  for(int i=0;i<(1<<s.l);i++)t.p[i]=at(basis,i);
  for(int i=0;i<(1<<s.h);i++)t.q[i]=at(basis,U(i)<<s.l);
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
 #define WAR(L,H,N,B) if(s.l==L&&s.h==H&&s.n==N&&s.b==B&&s.type=='w')warpKernel<L,H,N,B><<<grid,block>>>(tab,org,tiles,out);else
 #define GROUP(K,N) if(s.l==K&&s.h==K&&s.n==N&&s.type=='s')sharedKernel<K,N><<<grid,1<<K>>>(tab,org,tiles,out);else
 #define PACK(L,H,N) if(s.l==L&&s.h==H&&s.n==N&&s.type=='p')warpKernel<L,H,N,5,1><<<grid,block,block*4>>>(tab,org,tiles,out);else
 #define ST(L,H,N) if(s.l==L&&s.h==H&&s.n==N&&s.type=='m')warpKernel<L,H,N,5,0,true><<<grid,block>>>(tab,org,tiles,out);else
 #define LIFT(L,H,N,B) if(s.l==L&&s.h==H&&s.n==N&&s.b==B&&s.type=='x')warpKernel<L,H,N,B,2><<<grid,block>>>(tab,org,tiles,out);else
 #define SECOND(L,H,N,B,T,M) if(s.l==L&&s.h==H&&s.n==N&&s.b==B&&s.type==T)warpKernel<L,H,N,B,M><<<grid,block>>>(tab,org,tiles,out);else
 #define BOTH(L,H,N,B) SECOND(L,H,N,B,'y',3) SECOND(L,H,N,B,'z',4)
 BOTH(5,5,2,5) BOTH(6,6,2,5) BOTH(6,6,3,5) BOTH(7,7,2,5) BOTH(7,7,3,5) BOTH(7,7,3,4) BOTH(7,7,4,5) BOTH(8,8,2,5) BOTH(7,6,3,5) BOTH(6,7,3,5)
 #define VAR(K,N,T,M) if(s.l==K&&s.h==K&&s.n==N&&s.type==T)warpKernel<K,K,N,5,M><<<grid,block,(M==6||M==7)?block*8:0>>>(tab,org,tiles,out);else
 #define SET(K,N) VAR(K,N,'f',5) VAR(K,N,'r',6) VAR(K,N,'b',7)
 SET(5,3) SET(6,3) SET(6,4) SET(7,3) SET(7,4) SET(8,2)
 #define TILE(K,N) if(s.l==K&&s.h==K&&s.n==N&&s.type=='t'){if(block<(1<<K)||block%(1<<K))throw std::runtime_error("invalid group size");tileKernel<K,N><<<grid,block,N*block*4>>>(tab,org,tiles,out);}else
 TILE(5,3) TILE(6,3) TILE(6,4) TILE(7,3) TILE(7,4) TILE(8,2)
 #define COMPACT(K,N,T,M) if(s.l==K&&s.h==K&&s.n==N&&s.type==T)packedTile<K,N,M><<<grid,block,block*32>>>(tab,org,tiles,out);else
 #define COMPS(K,N) COMPACT(K,N,'a',0) COMPACT(K,N,'d',1) COMPACT(K,N,'e',2) COMPACT(K,N,'h',3)
 COMPS(6,3) COMPS(6,4) COMPS(7,3) COMPS(7,4) COMPS(8,3)
 #define R2(K,N,T,M) if(s.l==K&&s.h==K&&s.n==N&&s.type==T)warpKernel<K,K,N,5,M><<<grid,block,block*8>>>(tab,org,tiles,out);else
 R2(6,3,'j',8) R2(7,3,'j',8) R2(7,4,'j',8) R2(8,3,'j',8)
 R2(6,3,'u',9) R2(7,3,'u',9) R2(7,4,'u',9) R2(8,3,'u',9)
 #define LANE(K,N,T,B,D,M) if(s.l==K&&s.h==K&&s.n==N&&s.type==T)laneQueue<K,N,B,D,M><<<grid,block,block*4*D>>>(tab,org,tiles,out);else
 #define LANES(K,N) LANE(K,N,'l',4,8,0) LANE(K,N,'n',8,16,0) LANE(K,N,'o',4,8,1) LANE(K,N,'v',4,8,2)
 LANES(6,3) LANES(6,4) LANES(7,3) LANES(7,4)
 #define REG(K,N,T,I,E) if(s.l==K&&s.h==K&&s.n==N&&s.type==T)registerQueue<K,N,I,E><<<grid,block>>>(tab,org,tiles,out);else
 #define REGS(K,N) REG(K,N,'A',1,false) REG(K,N,'B',2,false) REG(K,N,'C',3,false) REG(K,N,'D',2,true)
 REGS(5,3) REGS(6,3) REGS(6,4) REGS(7,4)
 #define FAST(N,T,S,I) if(s.l==6&&s.h==6&&s.n==N&&s.type==T)fast64<N,S,I><<<grid,block>>>(tab,org,tiles,out);else
 #define FASTS(N) FAST(N,'E',0,2) FAST(N,'F',0,3) FAST(N,'G',1,3) FAST(N,'H',2,3) FAST(N,'I',3,3) FAST(N,'J',1,4)
 FASTS(3) FASTS(4)
 if(s.type=='M'&&s.l==6&&s.h==6&&s.n==4)registerQueue<6,4,3,false,true><<<grid,block>>>(tab,org,tiles,out);else
 #define GRID(K,N,B) if(s.l==K&&s.h==K&&s.n==N&&s.b==B&&s.type=='S')gridKernel<K,N,B><<<grid,1<<K>>>(tab,org,tiles,out);else
 GRID(6,3,6) GRID(6,3,7) GRID(7,3,6) GRID(7,3,7) GRID(8,3,6) GRID(8,3,7)
 #define ASY(L,H,N) if(s.l==L&&s.h==H&&s.n==N&&s.type=='C')registerQueue<(L>H?L:H),N,3,false,false,L,H><<<grid,block>>>(tab,org,tiles,out);else
 ASY(5,6,3) ASY(6,5,3) ASY(5,7,3) ASY(7,5,3) ASY(7,6,4) ASY(6,7,4) ASY(8,6,3) ASY(6,8,3)
 LIFT(5,5,2,5) LIFT(5,5,3,5) LIFT(5,5,3,4) LIFT(6,6,2,5) LIFT(6,6,3,5) LIFT(6,6,4,5) LIFT(6,6,3,4)
 LIFT(7,7,3,5) LIFT(7,7,4,5) LIFT(8,8,2,5) LIFT(5,6,3,5) LIFT(6,5,3,5) LIFT(7,6,3,5) LIFT(6,7,3,5)
 WAR(5,5,2,5) WAR(5,5,3,5) WAR(5,5,4,5) WAR(5,5,3,4) WAR(5,5,3,3)
 WAR(6,6,2,5) WAR(6,6,3,5) WAR(6,6,4,5) WAR(6,5,3,5) WAR(5,6,3,5)
 WAR(7,7,3,5) WAR(7,7,4,5) WAR(8,8,2,5) WAR(7,5,3,5) WAR(7,6,3,5) WAR(8,6,2,5)
 GROUP(5,3) GROUP(6,3) GROUP(7,3) GROUP(8,2)
 PACK(5,5,3) PACK(6,6,3)
 ST(5,5,3) ST(6,6,3) ST(7,7,3) ST(8,8,2)
 if(s.type=='g')genericKernel<<<grid,block>>>(tab,org,tiles,out);
 else throw std::runtime_error("unbuilt method");
 CK(cudaGetLastError());
 }
};
#include "cli.inc"
#include "audit.cuh"
