#include "rng.hpp"
#include <sstream>
#include <iostream>
#include <string>
extern "C" int fossil_biome(long long,int,int,int);
int main(){
    std::string line;
    while(std::getline(std::cin,line)){
        std::istringstream s(line);std::string type;int n,x,z;int64_t d,w;s>>type>>n>>d>>w>>x>>z;
        Raw wr{U(w)};U a=wr.odd(),b=wr.odd();
        bool admitted=false;
        for(int c=0;c<4;c++){
            int cx=x+(c&1),cz=z+(c>>1);
            Raw r((U(w)^(16*(U(cx)*a+U(cz)*b)))+salt(1));
            if(!gate(r,1))continue;
            auto p=position(r,1);
            if(fossil_biome(w,cx*16+p.x,p.y,cz*16+p.z))admitted=true;
        }
        if(admitted)std::cout<<line<<'\n';
    }
}
