#pragma once
#include "../deco_w4_mega_diamond_vein/rng.hpp"

__device__ int dist(Pos a,Pos b){
    return max(abs(a.x-b.x),max(abs(a.y-b.y),abs(a.z-b.z)));
}
// Use the shared solid-substrate stream for all seven small and both medium attempts.
struct Target {int unused;};
__device__ int proximity(Pos,int,int,Target){return 0;}
#include "../deco_w5_world_record_diamonds/solid_origins.cuh"

#include "fast_mask.cuh"

struct Stats {int buried,medium,small,overlay,pass;};
__device__ bool nearStart(U d,Pos &p,bool broad){
    Raw l(d+salt(20));
    if(!gate(l,20))return false;
    p=position(l,20);
    if(p.y< -58 || p.y> -38)return false;
    if constexpr(FOSSIL){
        Raw f(d+salt(1));
        if(!gate(f,1))return false;
        Pos q=position(f,1);int rot=bounded(f,4),idx=bounded(f,8);
        if(!broad && idx!=3 && idx!=4 && idx!=2 && idx!=5)return false;
        constexpr int xs[]={3,5,7,9,6,7,5,4}, zs[]={13,13,13,13,7,5,5,4};
        int base=max(-54,q.y-15-bounded(f,10));
        return abs(q.x-p.x)<=(rot%2?zs[idx]:xs[idx])/2+2 &&
               abs(q.z-p.z)<=(rot%2?xs[idx]:zs[idx])/2+2 &&
               p.y>=base-2 && p.y<=base+8;
    }else{
        Raw b(d+salt(21)),m(d+salt(19));
        return dist(position(b,21),p)<=6 || dist(position(m,19),p)<=6;
    }
}
template<bool broad,bool audit=false> __device__ Stats refine(U d,Pos p){
    int overlay=0;
    if constexpr(FOSSIL){
        Raw f(d+salt(1));f.next();position(f,1);f.next();int idx=bounded(f,8);
        bounded(f,10);f.next();
        constexpr int bones[]={37,61,97,121,86,75,58,32},gems[]={37,61,104,121,86,75,58,32};
        for(int j=0;j<bones[idx]+1;j++)f.next();
        for(int j=0;j<gems[idx];j++)overlay+=fraction(f)<=0.1f;
        if(overlay<(broad?9:17))return {0,0,0,overlay,0};
    }
    Raw b(d+salt(21));int buried=0,btight=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int delta=dist(position(b,21),p);
        buried+=delta<=6;btight+=delta<=4;
        if(j!=3){
            b.next();bounded(b,3);bounded(b,3);
            #pragma unroll
            for(int k=0;k<16;k++)b.next();
        }
    }
    if(buried<(broad||FOSSIL?1:2))return {buried,0,0,overlay,0};
    Raw m(d+salt(19));Pos first=position(m,19);
    int medium=dist(first,p)<=6;
    if(!broad && !FOSSIL && buried==2 && (!medium || !btight))return {buried,medium,0,overlay,0};
    // Other features can change discard draws. The CPU scorer resolves overlaps in placement order.
    constexpr int cutoff=FOSSIL?(broad?35:54):(broad?38:48);
    int bonus=FOSSIL?overlay:0,base=8*(buried+medium)+2*btight;
    int floor=FOSSIL?(broad?24:42):(broad?24:32);
    if constexpr(!audit){
        if(base+8+bonus<floor)return {buried,medium,0,overlay,0};
        if(base+bonus>=cutoff)return {buried,medium,0,overlay,1};
    }
    U mm=broad?screenMask<8>(m,first):voxelMask(m,first,8);
    for(int n=__popcll(mm);n>0;n--)m.next();
    medium+=dist(position(m,19),p)<=6;
    int heft=buried*8+medium*8+btight*2;
    if(!FOSSIL && heft<(broad?24:32))return {buried,medium,0,overlay,0};
    if(FOSSIL && heft+overlay<(broad?24:42))return {buried,medium,0,overlay,0};
    int small=0;Raw s(d+salt(18));SolidBlob prior[6];
    for(int j=0;j<7;j++){
        if constexpr(!audit){
            int weight=heft+bonus+small*3;
            if(weight>=cutoff)return {buried,medium,small,overlay,1};
            if(weight+(7-j)*3<cutoff)return {buried,medium,small,overlay,0};
        }
        Pos q=position(s,18);small+=dist(q,p)<=6;
        if(j!=6){
            if(!broad){advanceSolid(s,q,4,prior,j);continue;}
            U mask=screenMask<4>(s,q),free=mask;
            for(int k=0;k<j;k++){
                Pos o=prior[k].p;
                if(dist(o,q)>3)continue;
                for(U bits=free;bits;bits&=bits-1){
                    int bit=__ffsll(bits)-1;
                    int x=(bit&3)+q.x-o.x,y=((bit>>2)&3)+q.y-o.y,z=(bit>>4)+q.z-o.z;
                    if(unsigned(x)<4 && unsigned(y)<4 && unsigned(z)<4 && (prior[k].occupied>>(x+4*y+16*z)&1))free&=~(U(1)<<bit);
                }
            }
            prior[j]={q,mask};
            for(int draws=__popcll(free);draws>0;--draws)s.next();
        }
    }
    bool pass=heft+bonus+small*3>=cutoff;
    return {buried,medium,small,overlay,pass};
}
