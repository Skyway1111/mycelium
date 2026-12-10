#pragma once
#include "common.hpp"
#include <vector>

struct Row{U l,h;int rhs;};
struct Graph{Pair base;Basis axes;};

struct GeneralGraph{
    Pair base{};
    std::vector<Pair> axes;
    bool consistent=true;
    int rank=0;
};

inline GeneralGraph solveGeneral(std::vector<Row> rows){
    int m=int(rows.size());
    std::array<int,128> piv;piv.fill(-1);
    int r=0;
    auto bit=[](const Row& a,int j){return ((j<64?a.l:a.h)>>(j&63))&1;};
    for(int j=0;j<128&&r<m;j++){
        int p=r;while(p<m&&!bit(rows[p],j))p++;
        if(p==m)continue;
        std::swap(rows[p],rows[r]);
        for(int i=0;i<m;i++)if(i!=r&&bit(rows[i],j)){
            rows[i].l^=rows[r].l;rows[i].h^=rows[r].h;rows[i].rhs^=rows[r].rhs;
        }
        piv[j]=r++;
    }
    GeneralGraph g;g.rank=r;
    for(int i=r;i<m;i++)if(rows[i].rhs){g.consistent=false;return g;}
    auto set=[](Pair& v,int j){(j<64?v.l:v.h)|=1ull<<(j&63);};
    for(int j=0;j<128;j++)if(piv[j]>=0){
        if(rows[piv[j]].rhs)set(g.base,j);
    }else{
        Pair v{};set(v,j);
        for(int t=0;t<128;t++)if(piv[t]>=0&&bit(rows[piv[t]],j))set(v,t);
        g.axes.push_back(v);
    }
    return g;
}

inline Graph solve(std::array<Row,64> rows){
    std::vector<Row> v(rows.begin(),rows.end());
    auto g=solveGeneral(std::move(v));
    if(!g.consistent||g.rank!=64||g.axes.size()!=64)throw std::runtime_error("observation not full rank");
    Graph out{};out.base=g.base;
    for(int i=0;i<64;i++)out.axes[i]=g.axes[i];
    return out;
}

struct SideProjection{
    U base=0;
    std::vector<U> axes;
};

inline SideProjection projectSide(const GeneralGraph& g,bool useRight){
    SideProjection sp;
    sp.base=useRight?g.base.h:g.base.l;
    std::array<U,64> echelon{};
    for(const auto& ax:g.axes){
        U x=useRight?ax.h:ax.l;
        U orig=x;
        while(x){
            int j=63-std::countl_zero(x);
            if(!echelon[j]){echelon[j]=x;sp.axes.push_back(orig);break;}
            x^=echelon[j];
        }
    }
    return sp;
}
