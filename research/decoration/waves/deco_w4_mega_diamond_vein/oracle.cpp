#include "simulator.hpp"
#include <cstdio>
#include <iostream>
#include <sstream>
struct Audit {
    static constexpr bool audit=true;
    std::istream& in;long words=0,visits=0,writes=0;
    char peek(){in>>std::ws;return in.peek();}
    void tag(char c){char seen;in>>seen;if(seen!=c)throw std::runtime_error(std::string("expected ")+c+" got "+seen);}
    void pos(char c,Pos p){tag(c);Pos q;in>>q.x>>q.y>>q.z;if(p!=q)throw std::runtime_error(std::string("coordinate ")+c);}
    bool admit(Pos p){if(peek()!='P')return false;pos('P',p);return true;}
    bool geometry(){if(peek()!='G')return false;tag('G');return true;}
    bool fossilAllowed(){return peek()=='R';}
    void bone(Pos){}
    std::pair<bool,bool> substrate(Pos p){pos('V',p);int stone,air;in>>stone>>air;visits++;return {stone,air};}
    void write(Pos p,int){pos('W',p);writes++;}
};
struct Compared:Raw{
    Audit& audit;
    Compared(U seed,Audit& a):Raw(seed),audit(a){}
    unsigned bits(int n){audit.tag('R');int bits;unsigned word;audit.in>>bits>>word;auto v=Raw::bits(n);if(bits!=n||word!=v)throw std::runtime_error("RNG");audit.words++;return v;}
};
int main(){
    loadShapes();Audit a{std::cin};int streams=0;long counts[22]={};
    while(a.peek()=='S'){
        a.tag('S');int64_t d;int id,x,z;std::cin>>d>>id>>x>>z;Compared r(U(d)+salt(id),a);
        try{simulate(a,r,id,x*16,z*16);a.tag('E');}catch(std::exception& ex){std::cerr<<"D="<<d<<" index="<<id<<" "<<ex.what()<<" after "<<a.words<<" draws\n";return 1;}
        streams++;counts[id]++;
    }
    if(!streams||!std::cin.eof())return 2;
    for(int id:{1,18,19,20,21})std::cout<<"index "<<id<<" calls "<<counts[id]<<"\n";
    std::cout<<"Matched "<<streams<<" placed features, "<<a.words<<" draws, "<<a.visits<<" ore voxel visits, "<<a.writes<<" diamond writes.\n";
}
