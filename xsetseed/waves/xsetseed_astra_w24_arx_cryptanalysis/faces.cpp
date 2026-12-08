#include "common.hpp"
#include <map>
#include <set>
#include <string>

U quotient(const Basis& b,U x){
    U rem=0;
    while(x) {
        int j=63-std::countl_zero(x);U row=b.pivots[j];
        if(row)x^=row;
        else {U bit=U(1)<<j;rem|=bit;x^=bit;}
    }
    return rem;
}
struct Face {
    std::vector<U> values,seeds;
    Basis defect,hull;
    std::vector<U> linear;
    Face(const Mix& m,const Matrix& proj,int basis,U start,const std::vector<U>& dirs) {
        size_t size=size_t(1)<<dirs.size(); values.resize(size); seeds.resize(size);
        std::vector<U> raw(size,start), aff(size);
        linear.resize(dirs.size());
        for(size_t x=0;x<size;++x){
            if(x)raw[x]=raw[x&(x-1)]^dirs[std::countr_zero(x)];
            seeds[x]=m.seed(raw[x],basis);
            values[x]=proj(m.graph(seeds[x]));
            if(x) {
                if(std::has_single_bit(x))linear[std::countr_zero(x)]=values[x]^values[0];
                aff[x]=aff[x&(x-1)]^linear[std::countr_zero(x)];
                defect.add(values[x]^values[0]^aff[x]);
                hull.add(values[x]^values[0]);
            }
        }
    }
    void solve(U t,std::vector<U>& hits)const{
        if(hull.reduce(t^values[0]))return;
        U rhs=quotient(defect,t^values[0]);
        std::vector<U> cols=linear;
        for(U& c:cols)c=quotient(defect,c);
        std::vector<U> proj(values.size());
        for(size_t x=0;x<values.size();++x){
            if(x)proj[x]=proj[x&(x-1)]^cols[std::countr_zero(x)];
            if(proj[x]==rhs && values[x]==t)hits.push_back(seeds[x]);
        }
    }
};
void profiles(int n) {
    Mix m(n);Matrix projection(n);std::mt19937_64 rng(0xac791ULL+n);
    for(int basis:{0,1,2,3,4})for(int high:{0,1})for(int d:{4,5,6,7,8,9}){
        std::map<std::pair<int,int>,int> distribution;int exact_images=0;
        for(int rep=0;rep<64;++rep){
            std::vector<U> dirs(d);
            for(int i=0;i<d;++i)dirs[i]=U(1)<<(high?n-d+i:i);
            Face f(m,projection,basis,rng()&m.mask,dirs);
            ++distribution[{f.hull.size,f.defect.size}];
            std::set<U> img(f.values.begin(),f.values.end()); exact_images+=img.size();
        }
        std::cout<<"face "<<n<<" "<<basis<<" "<<high<<" "<<d<<" "<<exact_images;
        for(auto [r,c]:distribution)std::cout<<" "<<r.first<<","<<r.second<<"="<<c;
        std::cout<<"\n";
    }
}
void lists(int n){
    Mix m(n);Matrix projection(n);std::mt19937_64 rng(0x162eaecULL+n);
    int section=n<=24?n:16;
    for(int basis=0;basis<(n==24?1:5);++basis) {
        int d=std::min(7,section);
        U high=rng() & m.mask & ~low(section);
        auto h=[&](U seed){return projection(m.graph(seed));};
        std::array<U,4> targets{0,m.mask,h(m.seed(high|(rng()&low(section)),basis)),rng()&m.mask};
        std::array<std::vector<U>,4> ref,found;
        for(U x=0;x<(U(1)<<section);++x){
            U seed=m.seed(high|x,basis), obs=h(seed);
            for(int k=0;k<4;++k)if(obs==targets[k])ref[k].push_back(seed);
        }
        std::vector<U> dirs(d);
        for(int i=0;i<d;++i)dirs[i]=U(1)<<i;
        for(U s=high;s-high<(U(1)<<section);s+=U(1)<<d){
            Face face(m,projection,basis,s,dirs);
            for(int k=0;k<4;++k)face.solve(targets[k],found[k]);
        }
        std::cout<<"lists "<<n<<" "<<basis<<" "<<section;
        for(int k=0;k<4;++k){
            std::sort(found[k].begin(),found[k].end());std::sort(ref[k].begin(),ref[k].end());
            assert(found[k]==ref[k]);std::cout<<" "<<ref[k].size();
        }
        std::cout<<"\n";
    }
}
U rot(U x,int r,int n){return ((x<<r)&low(n))|(x>>(n-r));}
void trails(int n,int section) {
    Mix m(n);std::mt19937_64 rng(0x74616cULL+n); U s=rng()&m.mask&~low(section),size=U(1)<<section;
    // Include a lower and an upper toggle across each scaled first-round shift.
    for(int j:{m.a,std::min(2*m.a-1,n-1)}){
        U d=U(1)<<j | U(1)<<(j-m.a), e=U(1)<<(j-m.b), commutes=0, both=0, bct=0, rotations=0;
        int r=n/2;
        for(U x=0;x<size;++x){
            U u=s|x, t=u^d, h=(u+G)&m.mask, ht=(t+G)&m.mask;
            U f=m.f(u), ft=m.f(t), highdiff=m.f(h)^m.f(ht);
            assert(std::countr_zero(f^ft)==j-m.b);
            commutes+=(h^ht)==d;
            both+=std::countr_zero(highdiff)==j-m.b;
            bct+=(m.seed(f^e,4)^m.seed(ft^e,4))==d;
            rotations+=m.f(rot(u,r,n))==rot(f,r,n);
        }
        std::cout<<"trails "<<n<<" "<<section<<" "<<j<<" "<<std::hex<<s<<std::dec<<" "<<commutes<<" "<<both<<" "<<bct<<" "<<rotations<<"\n";
    }
}
int main(int argc,char**argv){
    if(argc<3)return 2;
    for(int i=2;i<argc;++i){
        int n=std::stoi(argv[i]); std::string mode=argv[1];
        if(mode=="matrix"){
            Matrix project(n);std::cout<<n;
            for(int side=0;side<2;++side)for(int j=0;j<n;++j)
                std::cout<<" "<<std::hex<<project(Wide(1)<<(side*64+j))<<std::dec;
            std::cout<<"\n";
        }else if(mode=="face")profiles(n);else if(mode=="lists")lists(n);
        else trails(n,std::min(n,n==64?22:32));
    }
}
