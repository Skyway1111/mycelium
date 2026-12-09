// A size-4 or size-8 sphere has radius <= 1. Only the eight block centers bracketing its center can lie inside.
template<int size>
__device__ U screenMask(Raw& r,Pos origin){
    float angle=fraction(r)*3.14159265358979323846f;
    int y0=bounded(r,3)-2,y1=bounded(r,3)-2;
    if(origin.y< -65){
        #pragma unroll
        for(int i=0;i<2*size;i++)r.next();
        return 0;
    }
    float sn,cs;__sincosf(angle,&sn,&cs);U mask=0;
    #pragma unroll
    for(int i=0;i<size;i++){
        float t=float(i)/size;
        constexpr float wave[]={1.f,1.382683432f,1.707106781f,1.923879533f,2.f,1.923879533f,1.707106781f,1.382683432f};
        float uniform=float(r.bits(26))*0x1p-26f;r.next();
        float radius=(wave[i*(8/size)]*(uniform*(size/16.f))+1.f)*0.5f;
        float cx=sn*(size/8.f)*(1-2*t)-0.5f,cz=cs*(size/8.f)*(1-2*t)-0.5f;
        float cy=y0+t*(y1-y0)-0.5f;
        int x=__float2int_rd(cx),y=__float2int_rd(cy),z=__float2int_rd(cz);
        float fx=cx-x,fy=cy-y,fz=cz-z;
        float d0=fx*fx+fy*fy+fz*fz-radius*radius;
        float dx=1-2*fx,dy=1-2*fy,dz=1-2*fz;
        unsigned bitset=0;
        #pragma unroll
        for(int iz=0;iz<=1;iz++){
            #pragma unroll
            for(int iy=0;iy<=1;iy++){
                float dd=d0+iz*dz+iy*dy;
                unsigned pair=unsigned(dd<0)|(unsigned(dd+dx<0)<<1);
                if(y+origin.y+iy>=-64)bitset|=pair<<(16*iz+4*iy);
            }
        }
        int base=x+2+4*(y+3)+16*(z+2);mask|=U(bitset)<<base;
    }
    return mask;
}
