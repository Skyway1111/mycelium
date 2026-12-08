#pragma once
#include "common.hpp"
struct Row{U l,h;int rhs;};
struct Graph{Pair base;Basis axes;};
Graph solve(std::array<Row,64> rows){
    std::array<int,128> piv;piv.fill(-1);int r=0;
    auto bit=[](Row a,int j){return ((j<64?a.l:a.h)>>(j&63))&1;};
    for(int j=0;j<128&&r<64;j++){
        int m=r;while(m<64&&!bit(rows[m],j))m++;if(m==64)continue;
        std::swap(rows[m],rows[r]);for(int i=0;i<64;i++)if(i!=r&&bit(rows[i],j)){
            rows[i].l^=rows[r].l;rows[i].h^=rows[r].h;rows[i].rhs^=rows[r].rhs;
        }piv[j]=r++;
    }
    if(r!=64)throw std::runtime_error("observation not full rank");
    Graph g{};int a=0;
    auto set=[](Pair&v,int j){(j<64?v.l:v.h)|=1ull<<(j&63);};
    for(int j=0;j<128;j++)if(piv[j]>=0){if(rows[piv[j]].rhs)set(g.base,j);}
    else{auto&v=g.axes[a++];set(v,j);for(int t=0;t<128;t++)if(piv[t]>=0&&bit(rows[piv[t]],j))set(v,t);}
    return g;
}
