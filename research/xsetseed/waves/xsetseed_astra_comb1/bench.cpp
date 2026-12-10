#include "common.hpp"
#include <immintrin.h>
struct Path{
    std::vector<int> ls{0},hs{0};std::vector<U> checks{0};U leftmask=0,rightmask=0;
    Path(const Matrix& B,const std::string& path){
        for(char c:path){
            assert(c=='H'||c=='L'||c=='D');
            int l=ls.back()+(c!='H'),h=hs.back()+(c!='L');
            if(l>ls.back()){leftmask=2*leftmask+1;rightmask*=2;}
            if(h>hs.back()){rightmask=2*rightmask+1;leftmask*=2;}
            ls.push_back(l);hs.push_back(h);checks.push_back(B.ready[l]&mask(h));
        }
        assert(ls.back()==B.n && hs.back()==B.n);
    }
};
struct Lev{U nodes=0,ok=0;};
struct Solver{
    Mix f;Matrix B;Path path;std::vector<U> keys;std::vector<Lev> levels;std::vector<U> ans;
    int depth_limit;U completions=0;
    Solver(int n,const char* matrix,std::string p,int depth):f(n),B(f,matrix),path(B,p),
        levels(path.ls.size()),depth_limit(depth){}
    void finish(int l,int h,U left,U right){
        U constrained=B.ready[l]&~mask(h),free=f.m&~(constrained|mask(h));
        U partial=right&mask(h);
        for(U subset=free;;subset=(subset-1)&free){
            U x=partial|subset;
            for(U piv=constrained;piv;piv&=piv-1){
                int j=std::countr_zero(piv);
                if((std::popcount(B.left[j]&(left^B.target))^std::popcount(B.high[j]&x))&1)x|=U(1)<<j;
            }
            U L=B.apply(x)^B.target,u=f.unx(L);
            assert(((left^L)&mask(l))==0);
            if(f.x(u+G)==x)ans.push_back(u);
            completions++;
            if(!subset)break;
        }
    }
    // The sorted interval represents the set of physical words sharing this prefix.
    void dfs(size_t lo,size_t hi,int j){
        if(lo==hi)return;
        levels[j].nodes++;
        U key=keys[lo];
        U l=rev(_pext_u64(key,path.leftmask))>>(64-f.n);
        U h=rev(_pext_u64(key,path.rightmask))>>(64-f.n);
        if(j && path.checks[j]!=path.checks[j-1] &&
           (B.fail(l,h)&(path.checks[j]^path.checks[j-1])))return;
        levels[j].ok++;
        if(j==depth_limit){
            if(j+1==int(levels.size())){assert(hi==lo+1);ans.push_back(f.unx(l));}
            else finish(path.ls[j],path.hs[j],l,h);
            return;
        }
        int bits=path.ls[j+1]-path.ls[j]+path.hs[j+1]-path.hs[j];
        int after=2*f.n-path.ls[j+1]-path.hs[j+1];
        if(hi-lo==1){dfs(lo,hi,j+1);return;}
        std::array<size_t,5> ends{};ends[0]=lo;int children=1<<bits;
        U base=(key>>(after+bits))<<bits;
        for(int z=1;z<children;z++)
            ends[z]=std::lower_bound(keys.begin()+ends[z-1],keys.begin()+hi,(base+z)<<after)-keys.begin();
        ends[children]=hi;
        for(int z=0;z<children;z++)dfs(ends[z],ends[z+1],j+1);
    }
    void run(){
        int n=f.n;size_t size=U(1)<<n;std::vector<U> ref;
        auto st=Clock::now();
        for(size_t u=0;u<size;u++)if(!B.fail(f.x(u),f.x(u+G)))ref.push_back(u);
        double brute=seconds(st);
        st=Clock::now();keys.resize(size);
        for(size_t u=0;u<size;u++){
            U l=rev(f.x(u))>>(64-n),h=rev(f.x(u+G))>>(64-n);
            keys[u]=_pdep_u64(l,path.leftmask)|_pdep_u64(h,path.rightmask);
        }
        {
            std::vector<U> tmp(size);
            for(int b=0;b<2*n;b+=8){
                std::array<size_t,256> pos{};for(U key:keys)pos[(key>>b)&255]++;
                size_t p=0;for(auto &z:pos){auto count=z;z=p;p+=count;}
                for(U key:keys)tmp[pos[(key>>b)&255]++]=key;
                keys.swap(tmp);
            }
        }
        double setup=seconds(st);st=Clock::now();dfs(0,size,0);double query=seconds(st);
        std::sort(ans.begin(),ans.end());assert(ans==ref);
        std::cout<<"# bits "<<n<<" brute "<<brute<<" setup "<<setup<<" dfs "<<query<<" solutions "<<ans.size()<<" completions "<<completions<<" seeds";
        for(U u:ans)std::cout<<' '<<u;
        std::cout<<'\n';
        std::cout<<"l,h,visited,survive\n";for(int i=0;i<=depth_limit;i++)std::cout<<path.ls[i]<<','<<path.hs[i]<<','<<levels[i].nodes<<','<<levels[i].ok<<'\n';
    }
};
int main(int argc,char**argv){assert(argc>=3);int n=std::stoi(argv[1]);assert(n<=28);
    std::string p=argc>3?argv[3]:std::string(n,'D');int depth=argc>4?std::stoi(argv[4]):p.size();
    assert(depth>=0 && depth<=int(p.size()));Solver(n,argv[2],p,depth).run();}

