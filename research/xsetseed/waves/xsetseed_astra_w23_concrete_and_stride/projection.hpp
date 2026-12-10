#pragma once

template<class Emit> void solve_projection(const std::array<Row,64>& rows,Emit emit){
    Graph graph=solve(rows);
    std::array<std::vector<U>,2> directions;
    for(unsigned side=0;side<2;side++){
        std::array<U,64> pivots{};
        for(auto pair:graph.axes){
            U v=side?pair.h:pair.l;
            while(v){
                unsigned j=std::bit_width(v)-1;
                if(!pivots[j]){pivots[j]=v;directions[side].push_back(v);break;}
                v^=pivots[j];
            }
        }
    }
    unsigned side=directions[1].size()<directions[0].size();
    auto& basis=directions[side];
    auto syndrome=[&](U x,unsigned which){
        U z=0;
        for(unsigned j=0;j<64;j++)
            z|=U(std::popcount(x&(which?rows[j].h:rows[j].l))&1)<<j;
        return z;
    };
    std::array<std::array<U,256>,8> lookup{};
    for(unsigned j=0;j<8;j++){
        std::array<U,8> cols;
        for(unsigned bit=0;bit<8;bit++)cols[bit]=syndrome(1ull<<(8*j+bit),side^1);
        for(unsigned v=1;v<256;v++)
            lookup[j][v]=lookup[j][v&(v-1)]^cols[std::countr_zero(v)];
    }
    U word=side?graph.base.h:graph.base.l,want=syndrome(word,side);
    for(unsigned i=0;i<64;i++)want^=U(rows[i].rhs)<<i;
    std::vector<U> changes;
    for(U v:basis)changes.push_back(syndrome(v,side));
    Model f(64);U last=mask(basis.size());
    for(U i=0;;++i){
        U inverse=f.u(word),seed=side?inverse-G:inverse;
        U other=f.f(side?seed:seed+G);
        U value=lookup[0][other&255];
        for(unsigned j=1;j<8;j++)value^=lookup[j][(other>>(8*j))&255];
        if(value==want)emit(seed);
        if(i==last)break;
        unsigned j=std::countr_zero(i+1);word^=basis[j];want^=changes[j];
    }
}
