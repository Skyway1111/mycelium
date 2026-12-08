// Exact minimum number of nonzeros needed on a translated set of rows.
#include <algorithm>
#include <bit>
#include <climits>
#include <iostream>
#include <vector>
struct Row{int a,b,dir;};
struct Trace{
    int k,best=INT_MAX;
    std::vector<Row> rows;
    std::vector<std::vector<int>> freq;
    void search(int d,int fresh,int newdir){
        int full=1<<d;
        std::vector<int> cost(full,1000), features(fresh);
        for(int i=0;i<d;i++){
            features[rows[i].a]|=1<<i;
            features[rows[i].b]|=1<<i;
        }
        auto allow=[&](int z){cost[z]=std::popcount(unsigned(z));};
        allow(0);
        for(int a=0;a<fresh;a++){
            allow(features[a]);
            for(int b=0;b<a;b++)allow(features[a]|features[b]);
        }
        for(int i=0;i<d;i++){
            int z=features[rows[i].a]|features[rows[i].b];
            for(int j=0;j<d;j++)if(rows[j].dir==rows[i].dir)z^=1<<j;
            allow(z);
        }
        for(int i=0;i<d;i++)
            for(int z=0;z<full;z++)
                if(!(z&(1<<i)))cost[z]=std::min(cost[z],cost[z|(1<<i)]);
        int bound=(k-d)*freq[1][1];
        for(int i=0;i<full;i++)if(freq[d][i]){
            if(cost[i]==1000)return;
            bound+=freq[d][i]*cost[i];
        }
        if(bound>=best)return;
        if(d==k){best=bound;return;}
        for(int a=0;a<=fresh;a++)
            for(int b=a+1;b<=fresh+1;b++){
                if(b>fresh && a<fresh)continue;
                rows[d]={a,b,newdir};
                search(d+1,std::max(fresh,b+1),newdir+1);
                for(int i=0;i<d;i++)if(rows[i].a==a && rows[i].b==b){
                    bool already=false;
                    for(int j=0;j<i;j++)already|=rows[j].dir==rows[i].dir;
                    if(!already){
                        rows[d].dir=rows[i].dir;
                        search(d+1,std::max(fresh,b+1),newdir);
                    }
                }
            }
    }
};
int main(int argc,char**argv){
    int r=std::stoi(argv[1]),k=argc-2;
    if(r<2||r>16||k<1||k>12)return 2;
    std::vector<int> x(k);
    for(int i=0;i<k;i++)x[i]=std::stoi(argv[i+2]);
    Trace t{k};
    t.rows.resize(k);
    for(int d=0;d<=k;d++)t.freq.emplace_back(1<<d);
    for(int y=0;y<(1<<r);y++){
        int z=0;
        for(int i=0;i<k;i++){
            int diff=x[i]^y,zeros=((1<<r)-1)^diff;
            if((diff&1)&&!(zeros&(zeros>>1)))z|=1<<i;
        }
        for(int d=0;d<=k;d++)t.freq[d][z&((1<<d)-1)]++;
    }
    t.search(0,0,0);
    std::cout<<r<<" "<<k<<" "<<t.best<<" "<<double(t.best)/(k*(1<<r))<<"\n";
}
