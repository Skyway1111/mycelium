// C++20 bitsliced DFS. Generated stages inline affine rows and projected carry checks.
#include <array>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <vector>
#include "native.hpp"
#include "slice.hpp"
struct Solver {
    std::array<U,4> out{};
    std::set<State> solutions;
    std::array<Count,129> count{};
    std::array<Slice,129> pattern{};
    std::array<int,129> shift{},kind{};
    bool prune=true;
    int lane_start_default=packed?47:30;
#ifdef PACKED
#include "packed.inc"
#else
#include "full.inc"
#endif
    std::array<Slice,slots> v{};
    void label(State label){
        if constexpr(packed){
            for(int k:{0,2}){
                U l=label[k/2];
                if(!(l&1)) throw std::invalid_argument("packed labels must be odd");
                out[k]=((l>>32)+((l>>31)&1))<<32;
                out[k+1]=l<<32;
            }
        }else{out[0]=label[0];out[1]=label[1];}
        initialize();
    }
    Wide planted(State s){
        U raw[10]={s[0],s[1]};
        std::array<U,4> outputs{};
        for(int k=0;k<(packed?4:2);k++){
            auto r=step(s);
            raw[2+2*k]=r.ca;raw[3+2*k]=r.cb;outputs[k]=r.out;
        }
        label(packed?pack(outputs):State{outputs[0],outputs[1]});
        Wide x=0;
        for(int i=0;i<width;i++){
            unsigned p=0;
            for(int k=0;k<10;k++) p^=std::popcount(raw[k]&coordinates[i][k]);
            x|=Wide(p&1)<<i;
        }
        return x;
    }
    void accept(U lo,U hi,int block,int lane) {
        State s{lo,hi};
        U raw[10]={lo,hi};
        for(int k=0;k<(packed?4:2);k++){
            U mask=packed?(~U(0)<<(32+(k&1))):~U(0);
            auto r=step(s);
            if((r.out ^ out[k])&mask) return;
            raw[2+k*2]=r.ca;raw[3+k*2]=r.cb;
        }
        if(!prune){
            for(int d=0;d<width;d++){
                int bit=0;for(int j=0;j<10;j++)bit^=std::popcount(raw[j]&coordinates[d][j]);
                if(((v[256+d].w[block]>>lane)^bit)&1)return;
            }
        }
        if(!solutions.insert({lo,hi}).second && prune) throw std::logic_error("duplicate recovery");
    }
    void run(int pins,Wide prefix,int lane_start){
        if(pins<0 || pins>width) throw std::invalid_argument("invalid prefix width");
        lane_start=std::max(pins,lane_start);
        int nlanes=std::clamp(width-lane_start,0,Slice::log_columns);
        Slice mask;
        for(int j=0;j<(1<<nlanes);j++)mask.w[j/64]|=U(1)<<(j%64);
        for(int i=0;i<=width;i++){
            shift[i]=nlanes-std::clamp(i-lane_start,0,nlanes);
            if(i==width)break;
            if(i<pins){kind[i]=0; pattern[i]=-U((prefix>>i)&1);}
            else if(i>=lane_start && i<lane_start+nlanes){
                kind[i]=1;Slice p;
                for(int j=0;j<(1<<nlanes);j++) p.w[j/64]|=U((j>>(i-lane_start))&1)<<(j%64);
                pattern[i]=p;
            }else kind[i]=2;
        }
        count.fill(0);solutions.clear();stage0(mask);
    }
};
U number(const char* s){
    char* end;U n=std::strtoull(s,&end,0);
    if(*end) throw std::invalid_argument("invalid integer");
    return n;
}
int main(int argc,char**argv) try{
    Solver solver;
    if(const char* lane=std::getenv("XORO_LANES")) solver.lane_start_default=std::stoi(lane);
    if(argc<2) throw std::invalid_argument("use solve, check or sample");
    std::string cmd=argv[1];
    if(cmd=="solve" || cmd=="slice"){
        if(argc!=4 && argc!=6 && argc!=7) throw std::invalid_argument("solve output0 output1 [prefixWidth prefixLow [prefixHigh]]");
        solver.label({number(argv[2]),number(argv[3])});
        Wide p=argc>=6?number(argv[5]):0;
        if(argc==7)p|=Wide(number(argv[6]))<<64;
        solver.run(argc>=6?number(argv[4]):0,p,solver.lane_start_default);
        Count total=0;for(Count n:solver.count)total+=n;
        for(auto [l,h]:solver.solutions)std::cout<<std::hex<<l<<" "<<h<<std::dec<<"\n";
        if(cmd=="slice"){std::cout<<"counts";for(int d=0;d<=solver.width;d++)std::cout<<" "<<decimal(solver.count[d]);std::cout<<"\n";}
        else std::cout<<"nodes "<<decimal(total)<<" solutions "<<solver.solutions.size()<<"\n";
    }else if(cmd=="check"){
        if(argc!=4)throw std::invalid_argument("check pairs seed");
        std::mt19937_64 gen(number(argv[3]));
        for(int i=0;i<std::stoi(argv[2]);i++){
            State s{gen(),gen()};Wide p=solver.planted(s);
            auto prefix=solver.width-(i<12?10:0);
            solver.prune=true;solver.run(prefix,p,prefix);
            if(!solver.solutions.contains(s)) throw std::logic_error("planted state lost");
            auto got=solver.solutions;
            if(i<12){
                solver.prune=false;solver.run(prefix,p,prefix);
                if(got!=solver.solutions) throw std::logic_error("subtree mismatch");
                Count nodes=0;for(Count v:solver.count) nodes+=v;
                if(nodes!=U(prefix)+(U(1)<<11)-1)throw std::logic_error("node count mismatch");
            }
        }
        std::cout<<"checked "<<argv[2]<<" planted transcripts and "<<std::min(12,std::stoi(argv[2]))<<" complete 10-bit suffixes\n";
    }else if(cmd=="sample"){
        if(argc!=6)throw std::invalid_argument("sample pairs draws prefixWidth seed");
        int pairs=std::stoi(argv[2]),draws=std::stoi(argv[3]),pins=std::stoi(argv[4]);
        std::mt19937_64 states(number(argv[5])),prefixes(number(argv[5])^0xd52c3d9159ec8847ULL);
        std::cout<<"pair,lo,hi,pins,draws,exact_nodes,subtree_seconds,estimated_nodes,estimated_seconds\n";
        for(int i=0;i<pairs;i++){
            State s{states(),states()}; auto p=solver.planted(s);
            solver.run(solver.width,p,solver.width);
            if(!solver.solutions.contains(s))throw std::logic_error("planted state lost");
            Count total=0;long double weighted=0;
            auto start=std::chrono::steady_clock::now();
            for(int j=0;j<draws;j++){
                Wide prefix=prefixes();prefix|=Wide(prefixes())<<64;
                solver.run(pins,prefix,solver.lane_start_default);
                for(int d=0;d<=solver.width;d++){
                    total+=solver.count[d];
                    weighted+=std::ldexp((long double)solver.count[d],std::min(d,pins));
                }
            }
            double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            std::cout<<std::setprecision(14)<<i<<","<<s[0]<<","<<s[1]<<","<<pins<<","<<draws<<","<<decimal(total)<<","<<seconds<<","<<double(weighted/draws)<<","<<std::ldexp(seconds/draws,pins)<<std::endl;
        }
    }else throw std::invalid_argument("unknown command");
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
