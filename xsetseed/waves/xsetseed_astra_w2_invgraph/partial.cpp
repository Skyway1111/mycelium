#include "common.hpp"
#include <fstream>
int main(){
    Model f(64);
    std::vector<std::array<int,3>> nodes;std::ifstream file("bdd.txt");int bit,lo,hi;
    while(file>>bit>>lo>>hi)nodes.push_back({bit,lo,hi});if(nodes.size()!=796)return 2;
    auto accept=[&](U d){int i=795;while(i>1){auto r=nodes[i];i=r[1+((d>>r[0])&1)];}return i==1;};
    auto four=[](U d){unsigned h=(d>>30)&3,l=d&3;return !((h==1&&l==3)||(h==2&&l==1));};
    for(U seed:{123ull,812ull}){
        U state=seed;auto m=random_matrix(64,state);Basis regular{};
        for(int i=0;i<64;i++)regular[i]={1ull<<i,m.col[i]};
        Split g(64,1,regular);if(g.shared)return 2;
        U u=randword(state);Pair base{f.f(u+G),f.f(u)};U no4=0,no36=0,empty4=0,empty36=0,actual36=0;
        constexpr U c=I1<<9,keep=mask(36)^(1ull<<9);constexpr int p=22;
        for(U j=0;j<(1ull<<(p-2));j++){
            U l[2]={I1*(f.y(base.l)&keep),I1*(f.y(base.l^g.axes[0].l)&keep)};
            for(int q=0;q<2;q++){
                Pair row=q?base^g.axes[1]:base;U h=I1*(f.y(row.h)&keep);bool strip4=false,strip36=false;
                for(int i=0;i<2;i++){
                    U d=h-l[i];bool f4=four(d)||four(d-c)||four(d+c),f36=accept(d)||accept(d-c)||accept(d+c);
                    strip4|=f4;strip36|=f36;no4+=!f4;no36+=!f36;
                    Pair point=i?row^g.axes[0]:row;U actual=I1*(f.y(point.h)-f.y(point.l));actual36+=accept(actual);
                    if((four(actual)&&!f4)||(accept(actual)&&!f36))throw std::runtime_error("unsound projection");
                }
                empty4+=!strip4;empty36+=!strip36;
            }
            if(j+1<(1ull<<(p-2)))base=base^g.axes[2+std::countr_zero(j+1)];
        }
        printf("{\"seed\":%llu,\"bits\":%d,\"reject4\":%llu,\"empty4\":%llu,\"reject36\":%llu,\"empty36\":%llu,\"actual36\":%llu}\n",seed,p,no4,empty4,no36,empty36,actual36);
    }
}
