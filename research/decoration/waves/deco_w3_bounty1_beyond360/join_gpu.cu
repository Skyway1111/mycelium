// Plane-free GPU implementation of the 16-bit native axis interval join.
#define JOIN_LIBRARY
#include "solver_v3.cu"
#include <map>
#include <tuple>
namespace axis {
constexpr int B=6,N=1<<B,H=1<<(B+4);
using T=Tile<B>;
constexpr int Sigs=H*H/2;
constexpr U J=1u<<17, E=(2*J+1)*((U(1)<<33)-1)+(J-1)+(U(2)<<32);
constexpr W guard=(E+((U(1)<<44)-1))>>44;
struct Group {unsigned char k,l,carry;U cols;};
struct Charts{W first[8],count[8];};
struct Part {U z;W sig;};
__global__ void table(ushort2* values){
    W i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=Sigs*N)return;
    W q=i%N,sig=i/N,d=sig/(H/2),t=(sig%(H/2)+W(M1)*q)&(H-1);
    U f=M2*((U(t)<<T::J)|(U(d^t)<<T::S));
    values[i]=make_ushort2(W(((J+1)*f)>>44),W((J*f)>>44));
}
DEV Part part(U u,W k,int offset) {
    U v=((u^(u>>30))&mask(T::J)&~(T::field<<T::M))|(U(k)<<T::M);
    U y=M1*v,yl=y&mask(T::J);
    W d=(yl>>T::S)&(H-1),t=((y>>T::J)+M1*((u>>T::J)+offset))&(H-1);
    W top=t&(H/2);return {((yl^(yl>>27))&~(U(H-1)<<T::S))*M2,(d^top)*(H/2)+(t^top)};
}
__global__ void targetBins(Params p,unsigned short* delta) {
    W i=blockIdx.x*blockDim.x+threadIdx.x,k=i/N,q=i%N;
    U fields=(U(k^q)<<T::M)|(U(q)<<T::J);
    U fix=p.dec^X;delta[i]=W(((fix>>4)-((fix^fields)>>4))>>44);
}
__global__ __launch_bounds__(256) void join(U firstTile,Params p,const Charts charts,const Group* all,
        const ushort2* bins,const unsigned short* delta,Out* out){
    U base=T::outside(firstTile+blockIdx.x,p),tr=base+G;
    W dp=(tr>>T::M)%N,lane=threadIdx.x%32,warp=threadIdx.x/32;
    __shared__ Part left[N],right[2][N];
    if(threadIdx.x<N)left[threadIdx.x]=part(base,threadIdx.x,0);
    for(W a=0;a<2;a++){
        U pivot=(tr&~(T::field<<T::M))+(U(a)<<(T::M+B));
        W dq=(pivot>>T::J)%N;
        if(threadIdx.x<2*N){
            W b=threadIdx.x/N,k=threadIdx.x%N;
            U side=(pivot&~(T::field<<T::J))+(U(b)<<(T::J+B));
            right[b][k]=part(side,k,int(dq)-int(b*N));
        }
        __syncthreads();
        W chart=((dp-W(G>>T::M))&(N-1))*4+((dq-W(G>>T::J))&(N-1))*2+a;
        for(W i=warp;i<charts.count[chart];i+=8){
            Group g=all[charts.first[chart]+i];Part l=left[g.k],h=right[g.carry][g.l];
            U center=((base^X^p.dec)>>4)-(J+1)*l.z-J*h.z;
            W low=W(center>>44)-guard-2;
            for(W q=lane;q<N;q+=32){
                W sum=bins[l.sig*N+q].x+bins[h.sig*N+q].y+delta[g.k*N+q];
                if(((g.cols>>q)&1) && ((sum-low)&65535)<2*guard+3)
                    verify((base|(U(g.k^q)<<T::M)|(U(q)<<T::J))^X,p,out);
            }
        }
        __syncthreads();
    }
}
void launch(U d,U first,U count,bool timing=false){
    if(first>(U(1)<<47)||count>(U(1)<<47)-first)throw std::runtime_error("tile range exceeds lane");
    Charts c{};std::vector<Group> flat;
    for(W apl=0;apl<2;apl++)for(W aq=0;aq<2;aq++)for(W a=0;a<2;a++){
        W dp=((G>>T::M)+apl)%N,dq=((G>>T::J)+aq)%N;
        std::map<std::tuple<W,W,W>,U> groups;
        for(W p=0;p<N;p++)for(W q=0;q<N;q++)if((p+dp)/N==a)
            groups[{p^q,((p+dp)^(q+dq))%N,(q+dq)/N}]|=U(1)<<q;
        W id=apl*4+aq*2+a;c.first[id]=flat.size();c.count[id]=groups.size();
        for(auto [key,cols]:groups){auto [k,l,b]=key;flat.push_back({(unsigned char)k,(unsigned char)l,(unsigned char)b,cols});}
    }
    ushort2* bins;Group* groups;unsigned short* delta;Out* out;
    CK(cudaMalloc(&bins,U(Sigs)*N*sizeof(*bins)));CK(cudaMalloc(&groups,flat.size()*sizeof(Group)));
    CK(cudaMalloc(&delta,N*N*sizeof(*delta)));CK(cudaMalloc(&out,sizeof(Out)));
    cudaEvent_t begin=nullptr,end=nullptr;double ms=0;
    if(timing){CK(cudaEventCreate(&begin));CK(cudaEventCreate(&end));}
    auto startTimer=[&](){if(timing)CK(cudaEventRecord(begin));};
    auto stopTimer=[&](){if(timing){CK(cudaEventRecord(end));CK(cudaEventSynchronize(end));
        float elapsed;CK(cudaEventElapsedTime(&elapsed,begin,end));ms+=elapsed;}};
    startTimer();CK(cudaMemcpy(groups,flat.data(),flat.size()*sizeof(Group),cudaMemcpyHostToDevice));
    Params p=params(d,1,0);table<<<Sigs*N/256,256>>>(bins);targetBins<<<N*N/256,256>>>(p,delta);
    stopTimer();double setup=ms;
    auto search=[&](auto&& self,U start,U n)->void{
        if(!n)return;
        if(n>1u<<20){self(self,start,n/2);self(self,start+n/2,n-n/2);return;}
        CK(cudaMemset(out,0,sizeof(Out)));startTimer();join<<<n,256>>>(start,p,c,groups,bins,delta,out);CK(cudaGetLastError());stopTimer();
        Out h0;CK(cudaMemcpy(&h0,out,sizeof(h0),cudaMemcpyDeviceToHost));
        if(h0.n>32 && n>1){self(self,start,n/2);self(self,start+n/2,n-n/2);}
        else if(h0.n>32){
            for(W i=0;i<N*N;i++){U w=T::seed(start*N*N+i,p);if(forward(w,p)==d)printf("seed %llu\n",(unsigned long long)w);}
        }else for(U i=0;i<h0.n;i++)printf("seed %llu\n",(unsigned long long)h0.hit[i]);
    };
    search(search,first,count);
    if(timing){printf("setup_ms %.6f\nms %.6f\n",setup,ms);CK(cudaEventDestroy(begin));CK(cudaEventDestroy(end));}
    CK(cudaFree(out));CK(cudaFree(delta));CK(cudaFree(groups));CK(cudaFree(bins));
}
}
#ifndef SMOKE
int main(int argc,char** argv)try{
    if(argc!=4){fprintf(stderr,"join_gpu AXIS_DEC FIRST_TILE TILE_COUNT\n");return 2;}
    axis::launch(number(argv[1]),number(argv[2]),number(argv[3]),true);return 0;
}catch(std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}

#endif
