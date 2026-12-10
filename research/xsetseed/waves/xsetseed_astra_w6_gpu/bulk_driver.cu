#include "kernel.cuh"
#include "registers.cuh"
#include "wave.cuh"
#include "extra.cuh"
#include "grouped.cuh"
#include "collect.cuh"
#include "shared.cuh"
#include "high.cuh"
#include "wrapped.cuh"
#include "quick.cuh"
#include "cache.cuh"
#include "tune.cuh"
#include "bulk.cuh"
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
 Tables* tab;Pair *delta;Output* out;int sm;Spec s;
 Device(const Basis& basis,Spec spec):s(spec){
  setupCarry();setupWrapped();Tables t{};int inner=s.l+s.h;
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
  unsigned nc=(32u<<(s.l+s.h));CK(cudaMalloc(&delta,nc*sizeof(Pair)));makeDeltas<<<(nc+255)/256,256>>>(tab,delta,s.l,s.h,32);
  cudaDeviceProp p;CK(cudaGetDeviceProperties(&p,0));sm=p.multiProcessorCount;
 }
 ~Device(){CK(cudaFree(delta));CK(cudaFree(out));CK(cudaFree(tab));}
 void clear(){CK(cudaMemset(out,0,sizeof(Output)));}
 Output result(){Output r;CK(cudaMemcpy(&r,out,sizeof(r),cudaMemcpyDeviceToHost));return r;}
 void launch(Pair org,U tiles,int block,int bp){
 int grid=sm*bp;
 #define BU(G,N,B,C,Z,L,O,T) if(s.n==N&&s.b==B&&s.type==T)bulkKernel<N,G,B,C,Z,L,O><<<grid,block,block*16>>>(tab,delta,org,tiles,out);else
 #define BUS(N,B) BU(1,N,B,0,32,256,1,'a') BU(2,N,B,0,32,256,1,'b') BU(2,N,B,0,64,256,1,'d') BU(2,N,B,1,32,256,1,'e') BU(2,N,B,2,32,256,1,'f')
 BUS(3,0) BUS(3,1) BUS(3,4) BUS(4,0) BUS(4,1) BUS(4,4) BUS(2,0)
 #define BS(K,N,C,Z,T) if(s.l==K&&s.n==N&&s.type==T)bulkShared<K,N,C,Z,1><<<grid,1<<K>>>(tab,delta,org,tiles,out);else
 #define BSS(K,N) BS(K,N,0,32,'G') BS(K,N,0,64,'H') BS(K,N,1,32,'I') BS(K,N,2,32,'J')
 BSS(6,3) BSS(7,2) BSS(7,3) BSS(7,4) BSS(8,3)
 #define R(K,N) if(s.l==K&&s.h==K&&s.n==N&&s.type=='C')registerQueue<K,N,3,false><<<grid,block>>>(tab,org,tiles,out);else
 R(5,3) R(6,3) R(6,4)
 if(s.type=='g')genericKernel<<<grid,block>>>(tab,org,tiles,out);
 else throw std::runtime_error("unbuilt method");
 CK(cudaGetLastError());
 }
};
#include "cli.inc"
#include "audit.cuh"
