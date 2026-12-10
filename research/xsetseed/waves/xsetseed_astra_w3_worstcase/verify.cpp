// CPU checks for the prefix queries and the paired native scanner.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>
using U=uint64_t;
constexpr U G=0x9e3779b97f4a7c15ULL, K=0xbf58476d1ce4e5b9ULL, J=0x94d049bb133111ebULL;
U mask(int w){return w==64?~U(0):(U(1)<<w)-1;}
U revshift(U x,int a){U v=x;for(int s=a;s<64;s+=a)v^=x>>s;return v;}
struct Model {
 int n,a,b; U m;
 using Bytes=std::array<std::array<U,256>,8>;
 Bytes L{},H{};
 U mix(U x)const{U v=x^(x>>a),y=(K*v)&m;return J*(y^(y>>b))&m;}
 U random=0x63378142cafebabeULL;
 U rnd(){random^=random<<13;random^=random>>7;random^=random<<17;return random;}
 Model(int width,int kind):n(width),a((30*n+32)/64),b((27*n+32)/64),m(mask(n)){
   if(kind<0)return;
   std::vector<U> l(n),r(n);for(int i=0;i<n;++i){l[i]=U(1)<<i;r[i]=U(1)<<i;}
   for(int z=0;z<8*n;++z){int i=rnd()%n,j=rnd()%n;if(i!=j){l[i]^=l[j];}}
   for(int z=0;z<8*n;++z){int i=rnd()%n,j=rnd()%n;if(i!=j){r[i]^=r[j];}}
   if(kind==1){for(int i=0;i<n;++i){r[i]=i>=n/2?l[i]:0;if(i>=n/2)l[i]=0;}}
   if(kind==2)r=l;
   for(int j=0;j<(n+7)/8;++j)for(int x=1;x<256;++x){int i=8*j+std::countr_zero((unsigned)x);
      L[j][x]=L[j][x&(x-1)]^(i<n?l[i]:0);H[j][x]=H[j][x&(x-1)]^(i<n?r[i]:0);}
 }
 U mat(const Bytes &T,U x)const{U z=0;for(int j=0;j<(n+7)/8;++j)z^=T[j][uint8_t(x>>(8*j))];return z;}
 U syndrome(U u)const{return mat(L,mix(u))^mat(H,mix((u+G)&m));}
};
struct Context{U C,c,d,low;};
Context context(Model &s,U v0,int h){
 const int r=s.n-h,e=r-s.b;U y=K*v0&s.m, lo=y&mask(r),d=(lo>>e)&mask(h);
 U base=J*((lo^(lo>>s.b))^(d<<e))&s.m;
 return {base>>e,y>>r,d,base&mask(e)};
}
U upper(Model&s,Context c,U q,int h){
 int p=s.b+h; U y=(K*q+c.c)&mask(h);
 return (c.C+J*((c.d^y)+(y<<s.b)))&mask(p);
}
struct Window{int pos,len,drop;U alpha;int gap;};
struct Group{int q0;std::vector<int> members;U id;};
using Shape=std::vector<int>;
struct Grouping{
 Model&s;int h,r;U hm;std::vector<std::pair<int,int>> intervals;
 std::map<Shape,std::vector<Group>> cache;U next_id=0;
 Grouping(Model& s,int h):s(s),h(h),r(s.n-h),hm(mask(h)){
   for(int p=r;p+h>0;p-=s.a)intervals.emplace_back(std::max(0,p),std::min(p+h,h)); 
   std::reverse(intervals.begin(),intervals.end());
 }
 Shape shape(U u0){
   Shape code;int last=0;
   for(auto [p,k]:intervals){
     U gm=mask(p-last),part=(u0>>last)&gm,g=(G>>last)&gm;
     // Carry transfer across the fixed gap. Values encode constant zero, identity, constant one.
     int gap=(part>gm-g)?2:(part==gm-g);
     code.push_back(gap);code.push_back((u0>>p)&mask(k));last=p+k;
   }
   return code;
 }
 const std::vector<Group>& groups(U u0){
   auto code=shape(u0);auto [it,fresh]=cache.try_emplace(code); if(!fresh)return it->second;
   std::map<std::vector<int>,std::vector<int>> bins;
   for(int q=0;q<=int(hm);++q){std::vector<int> sig, chunks;int carry=0, i=0;
     for(auto [p,k]:intervals){
       int gap=code[2*i],alpha=code[2*i+1];carry=gap==1?carry:gap/2;
       int raw=alpha^(q>>(h-k));
       int val=raw+int((G>>p)&mask(k))+carry;
       chunks.push_back(val&mask(k));carry=val>>k;
       if(++i<(int)intervals.size())sig.push_back(carry);
     }
     int right_top=chunks.back();
     for(size_t j=0;j+1<chunks.size();++j)
       sig.push_back(chunks[j]^(right_top>>(h-intervals[j].second)));
     bins[sig].push_back(q);
   }
   for(auto &[sig,list]:bins)it->second.push_back({list[0],list,next_id++});
   return it->second;
 }
};
U checkedPair(Model&s,U u,U target,std::vector<U>&out){
 const int n=s.n;U T=revshift(U(1)<<(n-1),s.a)&s.m,Tlow=T&mask(n-1);
 U right=(u+G)&s.m; bool good=((u^right)&Tlow)==0;
 auto both=[&](U raw){U v=raw^(raw>>s.a),y=K*v&s.m,w=y^(y>>s.b),x=J*w&s.m;
    // Toggling the highest input of the first multiplication toggles its highest output.
    U change=(U(1)<<(n-1))|(U(1)<<(n-1-s.b));
    U mate=(x+J*(change-2*(w&change)))&s.m;
    return std::pair<U,U>{x,mate};
 };
 auto l=both(u),r=both(right);
 if((s.mat(s.L,l.first)^s.mat(s.H,r.first))==target)out.push_back(u);
 U rmate=good?r.second:s.mix(((u^T)+G)&s.m);
 if((s.mat(s.L,l.second)^s.mat(s.H,rmate))==target)out.push_back(u^T);
 return good;
}
void run(int n,int h,int k,int kind,U start){
 Model s(n,kind);Grouping partition(s,h);int r=n-h,e=r-s.b;U m=s.m;
 U size=U(1)<<k,hm=mask(h),plant=(start+size/3)|((hm/2+1)<<r);
 U planted=revshift(plant,s.a)&m,target=s.syndrome(planted);
 std::vector<U> actual,expected,paired;
 U groups=0,visits=0,good=0;
 for(U i=0;i<size;++i){
   U v0=start+i,u0=revshift(v0,s.a)&m;
   auto l=context(s,v0,h);
   for(auto &group:partition.groups(u0)){
     ++groups;U dq=group.q0,repr=revshift(v0|(dq<<r),s.a)&m;
     U raw=(repr+G)&m,vr=raw^(raw>>s.a),off=((vr>>r)-dq)&hm;
     auto right=context(s,vr&mask(r),h);
     U residual=target^s.mat(s.L,l.low)^s.mat(s.H,right.low);
     // Materialize the requested portion of the context table on demand.
     for(U q:group.members){
       ++visits;U hi=s.mat(s.L,upper(s,l,q,h)<<e)^s.mat(s.H,upper(s,right,(q+off)&hm,h)<<e);
       U testRaw=revshift(v0|(q<<r),s.a)&m, rt=(testRaw+G)&m;
       if ((testRaw^(testRaw>>s.a))!=(v0|(q<<r)) || ((rt^(rt>>s.a))&mask(r))!=(vr&mask(r)) ||
           ((rt^(rt>>s.a))>>r)!=((q+off)&hm) || s.mix(testRaw)!=(l.low|(upper(s,l,q,h)<<e)) ||
           s.mix(rt)!=(right.low|(upper(s,right,(q+off)&hm,h)<<e)))throw std::runtime_error("invalid context");
       if(hi==residual)actual.push_back(testRaw);
     }
   }
   for(U q=0;q<=hm;++q){
     U raw=revshift(v0|(q<<r),s.a)&m;
     if(s.syndrome(raw)==target)expected.push_back(raw);
     if(!(raw>>(n-1)))good+=checkedPair(s,raw,target,paired);
   }
 }
 for(auto *v:{&actual,&expected,&paired})std::sort(v->begin(),v->end());
 if(actual!=expected||paired!=expected||visits!=(size<<h)||!std::binary_search(actual.begin(),actual.end(),planted))throw std::runtime_error("solution set mismatch");
 std::cout<<"{\"n\":"<<n<<",\"h\":"<<h<<",\"shard_start\":"<<start<<",\"bases\":"<<size
  <<",\"seeds\":"<<visits<<",\"matrix\":"<<kind<<",\"groups\":"<<groups<<",\"good_pairs\":"<<good
  <<",\"types\":"<<partition.cache.size()<<",\"solutions\":"<<actual.size()<<"}\n";
}
#ifndef SHARED_CORE
int main(int argc,char**argv){if(argc!=6)return 2;run(atoi(argv[1]),atoi(argv[2]),atoi(argv[3]),atoi(argv[4]),strtoull(argv[5],nullptr,0));return 0;}
#endif
