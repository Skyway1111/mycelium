#pragma once
// Small and medium ore fit in a 4 x 4 x 4 local mask. Its population
// gives the exact number of discard floats consumed in replaceable solid rock.
struct SolidBlob {Pos p;U occupied;};
__device__ U voxelMask(Raw& r,Pos p,int size){
    float angle=fraction(r)*3.14159265358979323846f;
    int y1=bounded(r,3)-2,y2=bounded(r,3)-2;
    if(p.y< -65){
        for(int i=0;i<2*size;i++)r.next();
        return 0;
    }
    double sn,cs;sincos(double(angle),&sn,&cs);
    U result=0;
    for(int i=0;i<size;i++){
        U high=r.bits(26);
        double random=double((high<<27)+r.bits(27))*0x1p-53;
        float t=float(i)/size;
        // The 4- and 8-sphere sequences land at exact multiples of 8192 or 4096 in Mth's table.
        const float wave[]={0.f,0.3826834323650898f,0.7071067811865475f,0.9238795325112867f,1.f,0.9238795325112867f,0.7071067811865475f,0.3826834323650898f};
        int index=size==4?2*i:i;
        double radius=((1.f+wave[index])*(random*size/16)+1)/2;
        double x=sn*size/8*(1-2*t),z=cs*size/8*(1-2*t),y=y1+t*(y2-y1);
        for(int ix=int(floor(x-radius));ix<=int(floor(x+radius));ix++){
            double ax=(ix+.5-x)/radius;
            for(int iy=max(-64-p.y,int(floor(y-radius)));iy<=int(floor(y+radius));iy++){
                double ay=(iy+.5-y)/radius;if(ax*ax+ay*ay>=1)continue;
                for(int iz=int(floor(z-radius));iz<=int(floor(z+radius));iz++){
                    double az=(iz+.5-z)/radius;
                    if(ax*ax+ay*ay+az*az<1){
                        int bit=(ix+2)+4*(iy+3)+16*(iz+2);result|=U(1)<<bit;
                    }
                }
            }
        }
    }
    return result;
}
__device__ void advanceSolid(Raw& r,Pos p,int size,SolidBlob* previous,int count){
    U mask=voxelMask(r,p,size),free=mask;
    for(int i=0;i<count;i++){
        auto old=previous[i];
        if(!old.occupied || abs(p.x-old.p.x)>3 || abs(p.y-old.p.y)>3 || abs(p.z-old.p.z)>3)continue;
        for(U bits=free;bits;bits&=bits-1){
            int bit=__ffsll(bits)-1;
            int x=(bit&3)+p.x-old.p.x,y=((bit>>2)&3)+p.y-old.p.y,z=(bit>>4)+p.z-old.p.z;
            if(unsigned(x)<4 && unsigned(y)<4 && unsigned(z)<4 && ((old.occupied>>(x+4*y+16*z))&1))free&=~(U(1)<<bit);
        }
    }
    previous[count]={p,mask};
    int draws=__popcll(free);for(int i=0;i<draws;i++)r.next();
}
__device__ int hiddenOrigins(U d,int dx,int dz,Target t){
    SolidBlob prior[8];Raw s(d+salt(18)),m(d+salt(19));int extra=0;bool previouslyCounted=true;
    for(int i=0;i<7;i++){
        Pos p=position(s,18);
        if(!previouslyCounted)extra+=3*proximity(p,dx,dz,t);
        previouslyCounted=previouslyCounted && p.y< -65;
        advanceSolid(s,p,4,prior,i);
    }
    auto first=position(m,19);advanceSolid(m,first,8,prior,7);
    extra+=8*proximity(position(m,19),dx,dz,t);
    return extra;
}
