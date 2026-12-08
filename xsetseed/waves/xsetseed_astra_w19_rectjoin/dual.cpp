// A probability certificate over true edges, checked against every nonempty rectangle.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>
using Matrix=std::vector<std::vector<int>>;
using Big=unsigned __int128;
Big power(Big x,int n) { Big y=1; while(n--) y*=x; return y; }

bool certified(const Matrix& mat) {
    int n=mat.size(), m=0;
    for(int x:mat.front()) m+=x;
    for(int i=0;i<n;++i) {
        int left=0,right=0;
        for(int j=0;j<n;++j) {left+=mat[i][j];right+=mat[j][i];}
        assert(left==m && right==m);
    }
    Matrix bound(n+1,std::vector<int>(n+1));
    for(int i=1;i<=n;++i) for(int j=1;j<=n;++j) {
        int lo=0,hi=m*std::min(i,j)+1;
        Big rhs=power(m,8)*power(i*j,5);
        while(lo+1<hi) {
            int mid=(lo+hi)/2;
            if(power(mid,8)*n*n<=rhs) lo=mid; else hi=mid;
        }
        bound[i][j]=lo;
    }
    std::vector<int> cols(n);
    unsigned prev=0;
    for(unsigned step=1;step<(1u<<n);++step) {
        unsigned set=step^(step>>1);
        int row=std::countr_zero(set^prev), sign=set>prev?1:-1;
        for(int j=0;j<n;++j) cols[j]+=sign*mat[row][j];
        prev=set;
        auto sorted=cols;
        std::sort(sorted.begin(),sorted.end(),std::greater<>());
        int sum=0,size=std::popcount(set);
        for(int j=0;j<n;++j) {
            sum+=sorted[j];
            if(sum>bound[size][j+1]) return false;
        }
    }
    return true;
}

// Integer minimum-cost assignment. A new permutation favors edges used less often.
std::vector<int> assignment(const Matrix& cost) {
    int n=cost.size();
    std::vector<int> u(n+1), v(n+1), p(n+1), way(n+1);
    for(int i=1;i<=n;++i) {
        p[0]=i; int j0=0;
        std::vector<int> best(n+1,1000000000); std::vector<bool> used(n+1);
        do {
            used[j0]=true;
            int i0=p[j0],delta=1000000000,j1=0;
            for(int j=1;j<=n;++j) if(!used[j]) {
                int cur=cost[i0-1][j-1]-u[i0]-v[j];
                if(cur<best[j]) {best[j]=cur;way[j]=j0;}
                if(best[j]<delta) {delta=best[j];j1=j;}
            }
            for(int j=0;j<=n;++j) if(used[j]) {u[p[j]]+=delta;v[j]-=delta;}
            else best[j]-=delta;
            j0=j1;
        } while(p[j0]);
        do {int j1=way[j0];p[j0]=p[j1];j0=j1;} while(j0);
    }
    p.erase(p.begin()); return p;
}
int main(int argc,char** argv) {
    int limit=argc==2?std::atoi(argv[1]):4;
    if(limit<2||limit>4) return 1;
    std::cout<<"L,ordered_patterns,certified_optimum_one,physical_dual,balanced_dual\n";
    for(int l=2;l<=limit;++l) {
        int n=1<<l, physical=0,balanced=0;
        for(int s=0;s<n;++s) for(int t=0;t<n;++t) {
            Matrix law(n,std::vector<int>(n));
            for(int x=0;x<n;++x) for(int y=0;y<n;++y)
                for(int c:{s,s+1}) for(int e:{t,t+1})
                    ++law[x^y][((x+c)^(y+e))&(n-1)];
            if(certified(law)) {++physical;continue;}
            Matrix weights(n,std::vector<int>(n));
            for(int k=1;k<=128;++k) {
                Matrix cost=weights;
                for(int i=0;i<n;++i)for(int j=0;j<n;++j)
                    if(!law[i][j])cost[i][j]=1000000;
                auto perm=assignment(cost);
                for(int j=0;j<n;++j) {int i=perm[j]-1;assert(law[i][j]);++weights[i][j];}
                if(k>=16 && (k&(k-1))==0 && certified(weights)){++balanced;break;}
            }
        }
        std::cout<<l<<','<<n*n<<','<<physical+balanced<<','<<physical<<','<<balanced<<'\n';
    }
}
