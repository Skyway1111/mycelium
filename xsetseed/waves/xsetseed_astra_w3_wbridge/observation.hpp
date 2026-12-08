#pragma once
#include "chart.hpp"
#include <fstream>
#include <string>
struct Row{U l,h;int rhs;};
struct Affine{Pair origin;Basis axes;std::vector<Row> rows;};
Affine read(int n,const char*path){
    std::ifstream in(path);Affine f{};f.rows.resize(n);
    for(auto &r:f.rows)if(!(in>>std::hex>>r.l>>r.h>>r.rhs)||(r.l|r.h)>mask(n)||(r.rhs&~1))
        throw std::runtime_error("invalid matrix row");
    std::string extra;if(in>>extra)throw std::runtime_error("extra matrix rows");
    auto rows=f.rows;std::vector<int> pivot(2*n,-1);int rank=0,dim=0;
    auto bit=[n](Row r,int j){return (j<n?r.l>>j:r.h>>(j-n))&1;};
    auto set=[n](Pair &v,int j){if(j<n)v.l|=1ull<<j;else v.h|=1ull<<(j-n);};
    for(int j=0;j<2*n&&rank<n;j++){
        int i=rank;while(i<n&&!bit(rows[i],j))i++;if(i==n)continue;
        std::swap(rows[i],rows[rank]);
        for(i=0;i<n;i++)if(i!=rank&&bit(rows[i],j)){
            rows[i].l^=rows[rank].l;rows[i].h^=rows[rank].h;rows[i].rhs^=rows[rank].rhs;
        }
        pivot[j]=rank++;
    }
    if(rank!=n)throw std::runtime_error("observation missing full row rank");
    for(int j=0;j<2*n;j++){
        if(pivot[j]>=0){if(rows[pivot[j]].rhs)set(f.origin,j);}
        else{Pair &v=f.axes[dim++];set(v,j);
            for(int t=0;t<2*n;t++)if(pivot[t]>=0&&bit(rows[pivot[t]],j))set(v,t);}
    }
    return f;
}
