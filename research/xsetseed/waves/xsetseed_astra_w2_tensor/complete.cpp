#include "../xsetseed_astra_comb1/common.hpp"
#include <immintrin.h>
using Table=std::array<std::array<U,256>,8>;
Table transform(const std::array<U,64> &rows){
    Table t{};
    for(int b=0;b<8;b++)for(int x=0;x<256;x++)for(int i=0;i<64;i++)t[b][x]|=U(std::popcount(rows[i]&(U(x)<<(8*b)))&1)<<i;
    return t;
}
U linear(const Table &t,U x){U y=0;for(int j=0;j<8;j++,x>>=8)y^=t[j][x&255];return y;}
struct Engine{
    Mix f{64};Matrix B{f,"../xsetseed_astra_comb1/matrix64"};Table bmap=transform(B.rows),inv;
    U free,pinned,count=0,covered=0;std::array<U,5> flips{};std::vector<U> hits;
    Engine(int extra){
        std::array<U,64> eq{},op{};
        for(int j=0;j<32;j++){eq[j]=B.rows[j]>>32;op[j]=U(1)<<j;}
        for(int j=0;j<32;j++){
            int k=j;while(k<32 && !(eq[k]>>j&1))k++;assert(k<32);std::swap(eq[j],eq[k]);std::swap(op[j],op[k]);
            for(int z=0;z<32;z++)if(z!=j && (eq[z]>>j&1)){eq[z]^=eq[j];op[z]^=op[j];}
        }
        inv=transform(op);free=0;
        for(int j=0;j<5;j++){flips[j]=undo(U(1)<<(59+j),30);free|=flips[j];}
        for(int j=0;extra>0;j=(j+13)%64)if(!(free>>j&1)){free|=U(1)<<j;extra--;}
    }
    void leaf(U fixed,U occupied){
        U active=0;for(int j=0;j<5;j++)if((free&flips[j])==flips[j] && !(occupied&flips[j]))active|=U(1)<<(59+j);
        U floating=free&~(occupied|active);
        U sub=0;do{
            U u=fixed|sub;I l=f.x(u),h=f.x(u+G);U rhs=I(l^B.target^linear(bmap,h));
            U xh=h|(linear(inv,rhs)<<32),xl=B.target^linear(bmap,xh);
            assert(I(xl)==l);U candidate=f.unx(xl),d=candidate^u;
            if(!((d^(d>>30))&~active) && f.x(candidate+G)==xh)hits.push_back(candidate);
            count++;covered+=U(1)<<std::popcount(active);
            sub=(sub-floating)&floating;
        }while(sub);
    }
    void descend(int i,int carry,U fixed,U occupied){
        while(i<63){
            int g=G>>i&1;U bit=U(1)<<i;
            if(g!=carry){
                if(free&bit){descend(i+1,0,fixed,occupied|bit);carry=1;fixed|=bit;occupied|=bit;}
                else carry=(fixed&bit)!=0;
            }
            i++;
        }
        leaf(fixed,occupied);
    }
};
int main(int argc,char**argv){
    Engine e(std::stoi(argv[1]));std::mt19937_64 rng(74105);
    std::cout<<"trial,free,groups,covered,hits,base_seconds,group_seconds\n";
    for(int trial=0;trial<5;trial++){
        U base=(trial==0?e.B.plant:rng())&~e.free;std::vector<U> brute;auto t=Clock::now();U s=0;
        do{U u=base|s;if(!e.B.fail(e.f.x(u),e.f.x(u+G)))brute.push_back(u);s=(s-e.free)&e.free;}while(s);
        double tb=seconds(t);t=Clock::now();e.covered=e.count=0;e.hits.clear();e.descend(0,0,base,0);double tg=seconds(t);
        std::sort(e.hits.begin(),e.hits.end());assert(brute==e.hits && e.covered==(U(1)<<std::popcount(e.free)));
        std::cout<<trial<<','<<std::popcount(e.free)<<','<<e.count<<','<<e.covered<<','<<brute.size()<<','<<tb<<','<<tg<<std::endl;
    }
}
