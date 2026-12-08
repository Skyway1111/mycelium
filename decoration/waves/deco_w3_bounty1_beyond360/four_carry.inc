// Two 32-column slices share all four translated carry rows for the same tile.
__global__ void allDirectory(W* map){
    using T=Tile<7>;constexpr W N=T::N;
    W i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=8*N*N)return;
    W k=i%N,q=(i/N)%N,chart=i/(N*N);
    W dp=((G>>T::M)+(chart>>2))%N,p=k^q,a=(p+dp)/N;
    W dq=((G>>T::J)+((chart>>a)&1))%N,b=(q+dq)/N;
    map[i]=16*((2*a+b)*N+(((p+dp)^(q+dq))%N));
}
__global__ __launch_bounds__(256,6) void allCarry(U firstTile,Params p,Out* out,
        const U* __restrict__ lut,const W* __restrict__ map){
    using T=Tile<7>;constexpr W N=T::N;__shared__ uint4 rows[4*N];
    W k=threadIdx.x%N,g0=blockIdx.y*64,g=g0+(threadIdx.x/N)*32;
    U base=T::outside(firstTile+blockIdx.x,p),tr=base+G;
    W dp=(tr>>T::M)%N;
    U piv=tr&~(T::field<<T::M),advance=U(1)<<(T::M+7);
    W c0=((piv>>T::J)-(G>>T::J))%N,c1=(((piv+advance)>>T::J)-(G>>T::J))%N;
    W chart=4*((dp-W(G>>T::M))%N)+2*c1+c0;
    Anchor a=anchor<7>(base,k,W(base>>T::J));
    for(W i=threadIdx.x;i<4*N;i+=256){
        U v=piv+(i/(2*N))*advance;
        U outside=(v&~(T::field<<T::J))+(U((i/N)%2)<<(T::J+7));
        Anchor h=anchor<7>(outside,i%N,W(v>>T::J));
        U ptr=reinterpret_cast<U>(lut+h.row+g0);
        rows[i]=make_uint4(W(h.z),W(h.z>>32),W(ptr),W(ptr>>32));
    }
    __syncthreads();
    W sharedBase=__cvta_generic_to_shared(rows);
    const W* column=map+(chart*N+g)*N+k;
    W bias=6*32768+12-(W((base^X^p.dec)>>36)<<15);
    W nearest=~0u;
    #pragma unroll
    for(W i=0;i<32;i++){
        W addr=sharedBase+column[i*N];U hz,ptr,x,y,dy;
        asm("ld.shared.v2.u64 {%0,%1},[%2];":"=l"(hz),"=l"(ptr):"r"(addr));
        asm("ld.global.nc.u64 %0,[%1];":"=l"(dy):"l"(ptr+8*((threadIdx.x/N)*32+i)));
        U dx=lut[a.row+g+i];
        asm("add.u64 %0,%1,%2;":"=l"(x):"l"(a.z),"l"(dx));
        asm("add.u64 %0,%1,%2;":"=l"(y):"l"(hz),"l"(dy));
        nearest=min(nearest,residual(x,y,bias));
    }
    W todo=__ballot_sync(~0u,nearest<=12*65536);
    while(todo){
        W key=__shfl_sync(~0u,k,__ffs(todo)-1),q=g+(threadIdx.x&31);
        verify((base|(U(q^key)<<T::M)|(U(q)<<T::J))^X,p,out);
        todo&=todo-1;
    }
}
