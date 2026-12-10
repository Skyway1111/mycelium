// Search for a high-occupancy (64-k)-flat of the 128 generator columns.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
using U=uint64_t;
using Columns=std::array<U,128>;
std::mt19937_64 rng(8987043);
Columns restart(Columns const &input,U low,U high){
    std::array<int,128> order{};std::iota(order.begin(),order.end(),0);std::shuffle(order.begin(),order.end(),rng);
    std::stable_partition(order.begin(),order.end(),[&](int j){return !((j<64?low>>j:high>>(j-64))&1);});
    U echelon[64]{},tags[64]{};int dim=0;
    for(int j:order){
        U s=input[j],t=U(1)<<dim;
        while(s){int i=63-std::countl_zero(s);if(!echelon[i]){echelon[i]=s;tags[i]=t;dim++;break;}s^=echelon[i];t^=tags[i];}
        if(dim==64)break;
    }
    Columns coords{};
    for(int j=0;j<128;j++){U z=input[j];while(z){int i=63-std::countl_zero(z);coords[j]^=tags[i];z^=echelon[i];}}
    return coords;
}
void change(Columns& z,int j,int q,int r){
    U v=z[q];
    int h=r+std::countr_zero(v>>r);
    for(auto &x:z){
        if((x>>h)&1)x^=v^(U(1)<<h);
        if(((x>>h)^(x>>j))&1)x^=(U(1)<<h)|(U(1)<<j);
    }
}
int main(int argc,char**argv){
    if(argc!=3&&argc!=5)return 2;int k=std::stoi(argv[1]),epochs=std::stoi(argv[2]),r=64-k;
    std::ifstream in("matrix64.txt");Columns cols{};
    for(int i=0;i<64;i++){U v;in>>std::hex>>v;cols[i]=U(1)<<i;for(int j=0;j<64;j++)cols[64+j]|=((v>>j)&1)<<i;}
    U seedLo=argc==5?std::stoull(argv[4],nullptr,16):0,seedHi=argc==5?std::stoull(argv[3],nullptr,16):0;
    int best=128;std::vector<unsigned char> counts(2<<k);
    for(int e=0;e<epochs;e++){
        bool useSeed=argc==5&&e%12!=11;auto z=restart(cols,useSeed?seedLo:0,useSeed?seedHi:0);int stale=0,local=0;
        if(useSeed&&e>0){int kicks=rng()%4;for(int z0=0;z0<kicks;z0++){int q=rng()%128;while(!(z[q]>>r))q=rng()%128;change(z,rng()%r,q,r);}}
        for(int it=0;it<90;it++){
            int score=0;for(U v:z)score+=(v>>r)==0;
            if(128-score<best){best=128-score;U l=0,h=0;for(int i=0;i<128;i++)if(z[i]>>r){if(i<64)l|=U(1)<<i;else h|=U(1)<<(i-64);}
                if(argc==5){seedLo=l;seedHi=h;}
                std::cout<<k<<" "<<best<<" "<<std::hex<<h<<" "<<l<<std::dec<<" "<<e<<" "<<it<<"\n";}
            if(score>local){local=score;stale=0;}else if(++stale>14)break;
            int bestNext=-1,jbest=0,qbest=-1;
            bool perturb=(rng()%6==0);
            for(int j=0;j<r;j++){
                unsigned sig[128];int zero=0;
                for(int q=0;q<128;q++){sig[q]=2*(z[q]>>r)+((z[q]>>j)&1);counts[sig[q]]++;zero+=sig[q]==0;}
                int offset=rng()%128;
                for(int t=0;t<128;t++){
                    int q=(t+offset)%128;if(sig[q]<2)continue;
                    int metric=(zero+counts[sig[q]])*256+int(rng()&255);
                    if(perturb)metric=int(rng()&65535);
                    if(metric>bestNext){bestNext=metric;jbest=j;qbest=q;}
                }
                for(unsigned s:sig)counts[s]=0;
            }
            change(z,jbest,qbest,r);
        }
    }
}
