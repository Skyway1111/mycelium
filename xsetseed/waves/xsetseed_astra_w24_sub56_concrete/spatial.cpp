#include "../../gpu/common.hpp"
#include <iostream>
#include <map>
#include <string>
using Wide=__uint128_t;
std::string decimal(Wide x){std::string t;do{t+=char('0'+x%10);x/=10;}while(x);return {t.rbegin(),t.rend()};}
struct Mass{Wide all=0,stride=0;};
struct BaseLaw {
    static constexpr U period=1ull<<37,inner=1ull<<27;
    int f,H;
    struct Point{unsigned phase;U prefix;};
    struct Low{U shift;int w,s;};
    std::vector<Point> pt;
    std::vector<Low> lows;
    std::vector<unsigned> index;
    U ht;
    BaseLaw(int k):f(1<<(10-k)),H(1<<(27-k)),ht(U(H)*H){
        pt.reserve(2*H);for(int j=1-H;j<H;j++)pt.push_back({unsigned(I1*U(j)&(inner-1)),U(H-std::abs(j))});
        std::sort(pt.begin(),pt.end(),[](auto x,auto y){return x.phase<y.phase;});
        U sum=0;for(auto& z:pt){U w=z.prefix;z.prefix=sum;sum+=w;}
        if(sum!=ht)throw std::runtime_error("middle mass");pt.push_back({unsigned(inner),sum});
        int cur=0;index.resize((inner>>8)+1);
        for(unsigned i=0;i<index.size();i++){while(pt[cur].phase<(i<<8))cur++;index[i]=cur;}
        std::vector<bool> allowed(f*f);
        for(int i=0;i<f;i++)for(int j=0;j<f;j++)for(int c=0;c<2;c++)
            allowed[(i^j)*f+(((i+G)^(j+(G>>30)+c))&(f-1))]=true;
        for(int d=1-f;d<f;d++){int s=0;
            for(int i=std::max(0,-d);i<std::min(f,f-d);i++)
                s+=allowed[(I1*i&(f-1))*f+(I1*(i+d)&(f-1))];
            lows.push_back({(I1*U(d)-G)&(period-1),f-std::abs(d),s});}
    }
    U belowMiddle(U z)const{
        if(z==inner)return ht;unsigned a=index[z>>8],b=index[(z>>8)+1];
        while(a<b){unsigned m=(a+b)/2;if(pt[m].phase<z)a=m+1;else b=m;}
        return pt[a].prefix;
    }
    Mass below(U t)const{
        U fraction=t&(period-1);Mass r;
        for(auto a:lows){
            U stop=(fraction+1023-(a.shift&1023))>>10;
            U beg=(-U(a.shift>>10))&(inner-1),end=beg+stop;
            U rem=(end>=inner?ht:0)+belowMiddle(end&(inner-1))-belowMiddle(beg);
            Wide w=Wide(t>>37)*ht+rem;r.all+=w*a.w;r.stride+=w*a.s;
        }
        return r;
    }
};
using Profile=std::array<U,16>;
struct Center{long long at;unsigned id;};
int main(int argc,char**argv)try{
    int k=argc==2?std::stoi(argv[1]):0;if(k<5||k>10)return 2;
    constexpr int lowbits=2,highbits=3,low=1<<lowbits,high=1<<highbits;
    U lower[low][low]{},upper[2*high-1][2*high-1]{};
    for(int gl=0;gl<low;gl++)for(int gh=0;gh<low;gh++)
        for(int l=0;l<low;l++)for(int h=0;h<low;h++)
            lower[(h-l)&(low-1)][((h^gh)-(l^gl))&(low-1)]|=1ull<<(gl*low+gh);
    for(int gl=0;gl<high;gl++)for(int gh=0;gh<high;gh++)
        for(int l=0;l<high;l++)for(int h=0;h<high;h++)
            upper[h-l+high-1][(h^gh)-(l^gl)+high-1]|=1ull<<(gl*high+gh);
    int p=64-k,cut=k-highbits,unit=1<<cut,d=(1<<k)-1;
    U m=1ull<<p,c1=I1<<(p-27),c2=I1<<(p-54);
    constexpr U neg=23610424336ull,len=49392123889ull;
    std::map<std::pair<U,U>,int> dict;std::vector<Profile> masks;
    std::vector<Center> centers;centers.reserve((2*d+1)*(2*d+1));
    for(int a=-d;a<=d;a++)for(int b=-d;b<=d;b++){
        U hi=0,lo=lower[a&(low-1)][b&(low-1)];
        int a0=a>>cut,b0=b>>cut;
        for(int x=a0;x<=a0+bool(a&(unit-1));x++)for(int y=b0;y<=b0+bool(b&(unit-1));y++)
            if(std::abs(x)<high&&std::abs(y)<high)hi|=upper[x+high-1][y+high-1];
        auto [it,newMask]=dict.emplace(std::make_pair(hi,lo),masks.size());
        if(newMask){Profile v{};for(int j=0;j<16;j++)if((lo>>j)&1)v[j]=hi;masks.push_back(v);}
        centers.push_back({static_cast<long long>((-c1*U(a)-c2*U(b)-neg)&(m-1)),unsigned(it->second)});
    }
    std::sort(centers.begin(),centers.end(),[](auto a,auto b){return a.at<b.at;});
    BaseLaw law(k);Mass total=law.below(m);
    for(int prec:{18,20,0}){
        Wide accepted=0,kept=0,posting=0,postingStride=0;
        auto accumulate=[&](const Profile& bits,Mass before,Mass after,unsigned count){
            unsigned ways=0;for(auto v:bits)ways+=std::popcount(v);
            auto w=after.all-before.all,s=after.stride-before.stride;
            accepted+=w*ways;kept+=s*ways;posting+=w*count;postingStride+=s*count;
        };
        if(prec){
            unsigned nb=1<<prec;int shift=p-prec;
            std::vector<Profile> bins(nb);std::vector<unsigned> posts(nb);
            for(auto c:centers){unsigned j=U(c.at)>>shift, end=((U(c.at)+len-1)>>shift);
                for(;j<=end;j++){auto& dest=bins[j&(nb-1)];auto& src=masks[c.id];
                    for(int i=0;i<16;i++)dest[i]|=src[i];posts[j&(nb-1)]++;}
            }
            Mass before{};for(unsigned j=0;j<nb;j++){auto after=law.below(U(j+1)<<shift);accumulate(bins[j],before,after,posts[j]);before=after;}
        }else{
            std::vector<Center> sorted;auto wrap=std::lower_bound(centers.begin(),centers.end(),m-len+1,[](auto c,U x){return U(c.at)<x;});
            for(auto it=wrap;it!=centers.end();++it)sorted.push_back({it->at-(long long)m,it->id});
            size_t left=0,right=sorted.size();sorted.insert(sorted.end(),centers.begin(),centers.end());
            U pos=0;Mass before{};
            while(pos<m){
                U next=std::min({m,right<sorted.size()?U(sorted[right].at):m,
                                 left<right?U(sorted[left].at+len):m});
                if(next>pos){auto after=law.below(next);Profile u{};
                    for(size_t j=left;j<right;j++){auto& v=masks[sorted[j].id];for(int i=0;i<16;i++)u[i]|=v[i];}
                    accumulate(u,before,after,right-left);before=after;pos=next;
                }
                while(left<right&&U(sorted[left].at+len)==pos)left++;
                while(right<sorted.size()&&U(sorted[right].at)==pos)right++;
            }
        }
        std::cout<<k<<','<<prec<<','<<centers.size()<<','<<masks.size()<<','<<decimal(total.all*1024)<<','<<decimal(accepted)<<','<<decimal(kept)<<','<<decimal(total.all)<<','<<decimal(posting)<<','<<decimal(postingStride)<<'\n'<<std::flush;
    }
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
