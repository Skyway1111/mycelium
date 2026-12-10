#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <vector>
using U=uint64_t;using W=__uint128_t;
constexpr U K1=0xbf58476d1ce4e5b9ULL;
unsigned char tr[108][16][4]={};
int param(int dl,int dh,int a,int b,int end){return (((dl+2*dh)*3+a)*3+b)*3+end;}
void prepare(){
    for(int dl=0;dl<2;dl++)for(int dh=0;dh<2;dh++)
    for(int aa=0;aa<3;aa++)for(int bb=0;bb<3;bb++)for(int end=0;end<3;end++){
        int p=param(dl,dh,aa,bb,end);
        for(int state=1;state<16;state++)for(int c=0;c<4;c++)if(state>>c&1)
        for(int a=0;a<2;a++)if(aa==2||a==aa)for(int b=0;b<2;b++)if(bb==2||b==bb){
            int l=a+dl+(c&1),h=b+dh+(c>>1);
            if(end!=2 && (l>>1)!=end)continue;
            tr[p][state][(a^b)+2*((l^h)&1)]|=1<<((l>>1)+2*(h>>1));
        }
    }
}
struct Language{
    U D;int fixed,carry,initial;
    std::vector<int> layers;
    Language(U word,int n,int s,int k,int fix,int c):D(word),fixed(fix),carry(c),initial(1<<(2*c)){
        U delta=word*K1;
        for(int i=0;i<k;i++){
            int a=i>=s?(fix>>(i-s)&1):2;
            int b=i<k-s?(fix>>i&1):2;
            layers.push_back(param(delta>>i&1,delta>>(i+s)&1,a,b,(i==s-1)?c:2));
        }
    }
};
U intersection(const Language& a,const Language& b){
    U counts[2][256]={};int ids[2][256],len=1,buf=0;
    int start=a.initial*16+b.initial;counts[0][start]=1;ids[0][0]=start;
    for(int i=0;i<(int)a.layers.size();i++){
        int tail=0;
        auto &ta=tr[a.layers[i]],&tb=tr[b.layers[i]];
        for(int j=0;j<len;j++){
            int s=ids[buf][j];U ways=counts[buf][s];counts[buf][s]=0;
            for(int q=0;q<4;q++){
                int u=ta[s>>4][q],v=tb[s&15][q];
                if(!u||!v)continue;
                int w=u*16+v;
                if(!counts[buf^1][w])ids[buf^1][tail++]=w;
                counts[buf^1][w]+=ways;
            }
        }
        if(!tail)return 0;
        len=tail;buf^=1;
    }
    U sum=0;for(int i=0;i<len;i++)sum+=counts[buf][ids[buf][i]];
    return sum;
}
std::string dec(W v){std::string s;do{s.push_back('0'+v%10);v/=10;}while(v);std::reverse(s.begin(),s.end());return s;}
int main(int argc,char**argv){
    if(argc!=6)return 1;
    int n=atoi(argv[1]),k=n/2,s=(27*n+32)/64,h=k-s;
    U base=strtoull(argv[2],nullptr,0);
    int bits=atoi(argv[3]),num=atoi(argv[4]),seed=atoi(argv[5]);
    if(s>k || 2*k>n || s+k>n || num>(U(1)<<bits))return 1;
    prepare();std::mt19937_64 rng(seed);
    std::vector<Language> pool;std::set<U> seen;W sum=0,square=0;
    std::vector<unsigned> actual(n<=20?U(1)<<(2*k):0);
    for(int i=0;i<num;i++){
        U D;do{D=base+(rng()&((U(1)<<bits)-1));}while(!seen.insert(D).second);
        int fix=rng()&((1<<h)-1),c=rng()&1;
        Language a(D,n,s,k,fix,c);
        U cards=intersection(a,a);
        if(n<=20){
            std::set<U> expect;U lo=(1<<k)-1,delta=D*K1,yMask=(U(1)<<(s+k))-1;
            for(U y=0;y<=yMask;y++){
                if(((y>>s)&((1<<h)-1))!=U(fix))continue;
                if((((y&((U(1)<<s)-1))+(delta&((U(1)<<s)-1)))>>s)!=U(c))continue;
                U yh=(y+delta)&yMask;
                U pair=((y^(y>>s))&lo)|(((yh^(yh>>s))&lo)<<k);
                expect.insert(pair);
            }
            if(expect.size()!=cards)return 2;
            for(U q:expect)actual[q]++;
        }
        sum+=cards;square+=cards;
        for(const auto &b:pool)square+=2*W(intersection(a,b));
        pool.push_back(a);
        if(((i+1)&i)==0||i+1==num){
            U covered=0;W direct_sum=0,direct_square=0;
            for(U c:actual){covered+=(c!=0);direct_sum+=c;direct_square+=c*c;}
            if(!actual.empty() && (direct_sum!=sum || direct_square!=square))return 3;
            printf("{\"n\":%d,\"seed\":%d,\"D_base\":\"%lx\",\"block_bits\":%d,\"languages\":%d,\"sum_sizes\":%s,\"sum_ordered_intersections\":%s,\"small_width_exact_union\":%lu}\n",n,seed,base,bits,i+1,dec(sum).c_str(),dec(square).c_str(),covered);
            fflush(stdout);
        }
    }
}

