#pragma once
#include "rng.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
struct Template {int x,y,z;std::vector<Pos> points;};
inline Template shapes[8][2];
inline void loadShapes(){
    std::ifstream file("results/templates.txt");std::string name;
    for(auto& pair:shapes)for(auto& s:pair){
        int n=0;file>>name>>s.x>>s.y>>s.z>>n;s.points.resize(n);
        for(auto& p:s.points)file>>p.x>>p.y>>p.z;
    }
    if(!file)throw std::runtime_error("fossil templates");
}
template<class R> double nextDouble(R& r){U hi=r.bits(26);return ((hi<<27)+r.bits(27))*0x1p-53;}
struct Sphere {double x,y,z,r;};
template<class E,class R> void ore(E& env,R& rng,Pos p,int id){
    int n=id==18?4:id==20?12:8;
    float angle=fraction(rng)*float(M_PI);
    double vx=std::sin(double(angle))*n/8, vz=std::cos(double(angle))*n/8;
    double y1=p.y+bounded(rng,3)-2, y2=p.y+bounded(rng,3)-2;
    if(!env.geometry())return;
    if(p.y < -65 && !E::audit){for(int i=0;i<n;i++)nextDouble(rng);return;}
    Sphere s[12];
    for(int i=0;i<n;i++){
        float t=float(i)/n;
        int lut=int((float(M_PI)*t)*10430.378f)&65535;
        float wave=float(std::sin(lut*(2*M_PI/65536)))+1.0f;
        double radius=(wave*(nextDouble(rng)*n/16)+1)/2;
        double x1=p.x+vx,x2=p.x-vx,z1=p.z+vz,z2=p.z-vz;
        s[i]={x1+t*(x2-x1),y1+t*(y2-y1),z1+t*(z2-z1),radius};
    }
    for(int i=0;i<n-1;i++)if(s[i].r>0)for(int j=i+1;j<n;j++)if(s[j].r>0){
        double dx=s[i].x-s[j].x,dy=s[i].y-s[j].y,dz=s[i].z-s[j].z,dr=s[i].r-s[j].r;
        if(dr*dr>dx*dx+dy*dy+dz*dz){if(dr>0)s[j].r=-1;else s[i].r=-1;}
    }
    uint64_t seen[8]={};
    for(int i=0;i<n;i++){
        auto [cx,cy,cz,r]=s[i];if(r<0)continue;
        for(int x=int(floor(cx-r));x<=int(floor(cx+r));x++){
            double dx=(x+0.5-cx)/r;if(dx*dx>=1)continue;
            for(int y=std::max(-64,int(floor(cy-r)));y<=int(floor(cy+r));y++){
                double dy=(y+0.5-cy)/r;if(dx*dx+dy*dy>=1)continue;
                for(int z=int(floor(cz-r));z<=int(floor(cz+r));z++){
                    double dz=(z+0.5-cz)/r;
                    if(dx*dx+dy*dy+dz*dz>=1)continue;
                    U bit=U(1)<<((x&7)*8+(y&7));if(seen[z&7]&bit)continue;seen[z&7]|=bit;
                    Pos q{x,y,z};auto [eligible,air]=env.substrate(q);
                    if(!eligible)continue;
                    bool check=id==21 || fraction(rng)<(id==20?0.7f:0.5f);
                    if(!check||!air)env.write(q,id);
                }
            }
        }
    }
}
template<class E,class R>void fossil(E& env,R&r,Pos p){
    int rot=bounded(r,4),idx=bounded(r,8),bury=bounded(r,10);
    if(!env.fossilAllowed())return;
    auto& pair=shapes[idx];std::vector<Pos> gems;
    for(int overlay=0;overlay<2;overlay++){
        auto& s=pair[overlay];bounded(r,1);
        for(auto b:s.points){
            if(fraction(r)>(overlay?0.1f:0.9f))continue;
            int x=b.x,z=b.z;
            if(rot==1){x=s.z-1-b.z;z=b.x;}
            if(rot==2){x=s.x-1-b.x;z=s.z-1-b.z;}
            if(rot==3){x=b.z;z=s.x-1-b.x;}
            Pos q{p.x-(rot%2?s.z:s.x)/2+x,std::max(-54,p.y-15-bury)+b.y,p.z-(rot%2?s.x:s.z)/2+z};
            if(!overlay)env.bone(q);else gems.push_back(q);
        }
    }
    for(auto q:gems)env.write(q,1);
}
template<class E,class R>void simulate(E& env,R&r,int id,int x,int z){
    if(!gate(r,id))return;
    int count=id==18?7:id==19?2:id==21?4:1;
    for(int i=0;i<count;i++){
        auto p=position(r,id);p.x+=x;p.z+=z;
        if(!env.admit(p))continue;
        if(id==1)fossil(env,r,p);else ore(env,r,p,id);
    }
}
