// Exact census over window shapes, using multiplicities for all unobserved raw gaps.
#define SHARED_CORE
#include "verify.cpp"

#include <string>
using Big=__uint128_t;
std::string decimal(Big n){if(!n)return "0";std::string a;while(n){a.push_back(char('0'+n%10));n/=10;}std::reverse(a.begin(),a.end());return a;}
int main(int argc,char**argv){
 int h=argc>1?atoi(argv[1]):5;Model s(64,0);Grouping gp(s,h);Big count=0,total=0;
 auto dfs=[&](auto&&self,size_t j,int last,U raw,Big weight)->void {
    if(j==gp.intervals.size()){auto &groups=gp.groups(raw);count+=weight*groups.size();total+=weight;return;}
    auto [p,len]=gp.intervals[j];U gm=mask(p-last),g=(G>>last)&gm;
    std::array<U,3> weights={gm-g,1,g};
    for(int type=0;type<3;++type){if(!weights[type])continue;
      U example=type==0?0:type==1?gm-g:gm;
      U prefix=raw|(example<<last);
      U limit=j+1==gp.intervals.size()?1:U(1)<<len;
      for(U x=0;x<limit;++x)self(self,j+1,p+len,prefix|(x<<p),weight*weights[type]);
    }
 };
 dfs(dfs,0,0,0,1);
 if(total!=(Big(1)<<(64-h)))return 1;
 std::cout<<"{\"h\":"<<h<<",\"base_words\":"<<decimal(total)<<",\"groups\":"<<decimal(count)<<"}\n";
}
