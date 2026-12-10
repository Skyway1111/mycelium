// The row digit starts immediately above the fixed residue. Carry from G into
// that digit is constant across every column in the launch.
template<int R,int Mode,int UO,int Opt,int Block,bool Audit=false>
__global__ __launch_bounds__(Block) void strip(U firstPrefix,Params p,Output* out) {
    __shared__ U delta[R];
    int cut=p.f+__builtin_ctz(R);
    U groupBase=firstPrefix+U(blockIdx.x)*Block*R;
    U world=((groupBase+U(threadIdx.x)*R)<<p.f)|p.residue;
    U field=U(R-1)<<p.f, base=(world^X)&~field;
    U b0=base+G,b1=b0+(U(1)<<cut);
    U blockLo=(groupBase<<p.f)^X;
    U start=blockLo&~mask(cut+__builtin_ctz(Block));
    U last=start+mask(cut+__builtin_ctz(Block));
    bool seam=((start+G)>>(30+p.f))!=((last+G)>>(30+p.f));
    W target=W((world^p.dec)>>(p.f+31));
    if(seam) {
        for(int q=0;q<R;q++) {
            U u=base|(U(q)<<p.f);
#ifdef TILE_AUDIT
            if constexpr(Audit) {auditFirst<Mode>(u^X,first(u),first(u+G),p,out); continue;}
#endif
            if(fromProducts<Mode>(first(u),first(u+G),target,p)) verify(u^X,p,out);
        }
        return;
    }
    W am=W(start>>(30+p.f))&(R-1);
    W bm=W((start+G)>>(30+p.f))&(R-1);
    W g=W((G+((p.residue^X)&mask(p.f)))>>p.f)&(R-1);
    U inc=M1<<p.f;
    for(int i=threadIdx.x;i<R;i+=Block) {
        W q=i^am;
        delta[i]=inc*(((q+g)^(bm))&(R-1));
    }
    __syncthreads();
    U pa=((base^(base>>30))&~field)*M1;
    U pb0=((b0^(b0>>30))&~field)*M1,pb1=((b1^(b1>>30))&~field)*M1;
    for(int group=0;group<R;group+=32) {
        W bits=0;
        W low=(group^am)&~31u;
        U common=low+g>=R ? pb1 : pb0;
        #pragma unroll UO
        for(int bit=0;bit<32;bit++,pa+=inc) {
            int i=group+bit;
            U b=(((i^am)+g)>=R?pb1:pb0);
            if constexpr(Opt) b=low+g+31>=R && low+g<R ? b : common;
#ifdef TILE_AUDIT
            if constexpr(Audit) {
                U w=(base|(U(i^am)<<p.f))^X;
                if(target!=W((w^p.dec)>>(p.f+31))) atomicAdd(&out->count,1ull);
                auditFirst<Mode>(w,pa,delta[i]+b,p,out); continue;
            }
#endif
            bits=(bits<<1)|W(fromProducts<Mode>(pa,delta[i]+b,target,p));
        }
        while(bits) {
            W q=(group+32-__ffs(bits))^am;
            verify((base|(U(q)<<p.f))^X,p,out);
            bits&=bits-1;
        }
    }
}
template<int R,int Mode,int UO,int Opt,int Block>
void stripRange(U start,U n,Params p,Output* out) {
    constexpr U width=R*Block;
    U head=std::min(n,(-start)&(width-1));
    if(p.f+__builtin_ctz(R)>30 || p.f+__builtin_ctz(R*Block)>p.f+31) head=n;
    if(head) linear<0,1><<<(head+255)/256,256>>>(start,head,p,out);
    start+=head; n-=head;
    if(n>=width) strip<R,Mode,UO,Opt,Block><<<n/width,Block>>>(start,p,out);
    if(U tail=n%width) linear<0,1><<<(tail+255)/256,256>>>(start+n-tail,tail,p,out);
}
