// All neighborhoods of arbitrary row sets at widths through six.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

using Word=std::uint64_t;
using Wide=__uint128_t;

int digit(const std::string& period,int width,int phase){
    int out=0;
    for(int i=0;i<width;++i) out|=(period[(i+phase)%period.size()]-'0')<<i;
    return out;
}
void audit(const std::string& a,const std::string& b,int width,int pa,int pb){
    int size=1<<width, s=digit(a,width,pa), t=digit(b,width,pb);
    std::vector<Word> rows(size);
    for(int x=0;x<size;++x) for(int y=0;y<size;++y)
        for(int c: {0,1}) for(int e: {0,1})
            rows[x^y]|=Word(1)<<(((x+s+c)^(y+t+e))&(size-1));
    std::unordered_set<Word> known{0};
    std::vector<Word> unions{0};
    for(Word row:rows){
        std::size_t end=unions.size();
        for(std::size_t i=0;i<end;++i){
            Word both=unions[i]|row;
            if(known.insert(both).second) unions.push_back(both);
        }
    }
    int hits=0;
    for(Word mask:unions){
        int neighbors=std::popcount(mask), count=0;
        for(Word row:rows) count+=(row&~mask)==0;
        if(count && Wide(neighbors)*neighbors*neighbors*neighbors*neighbors<
                    Wide(count)*count*count*size*size) ++hits;
    }
    std::cout<<a<<','<<b<<','<<pa<<','<<pb<<','<<width<<','<<unions.size()<<','<<hits<<'\n';
}
int main(int argc,char** argv){
    int stop=argc>1?std::stoi(argv[1]):6;
    if(stop<1||stop>6)return 1;
    std::cout<<"left,right,phase_left,phase_right,width,distinct_unions,hits\n";
    for(int L=1;L<=stop;++L){
        for(int p=0;p<3;++p)audit("001","010",L,p,p);
        for(int p=0;p<4;++p)audit("0001","0010",L,p,p);
        for(auto a:{"01","10"})for(auto b:{"001","010","100","011","101","110"})audit(a,b,L,0,0);
    }
}
