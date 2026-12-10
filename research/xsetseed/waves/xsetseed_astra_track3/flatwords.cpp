#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <cstring>
#include <omp.h>
using namespace std;
using U=uint64_t;
using W=uint32_t;
constexpr U H[]={0xaaaaaaaaaaaaaaaa,0xcccccccccccccccc,0xf0f0f0f0f0f0f0f0,
                 0xff00ff00ff00ff00,0xffff0000ffff0000,0xffffffff00000000};
static U mix(U x,int n,U mask){
    int a=(30*n+32)/64,b=(27*n+32)/64;
    x=((x^(x>>a))*0xBF58476D1CE4E5B9)&mask;
    return ((x^(x>>b))*0x94D049BB133111EB)&mask;
}
static void move_bits(vector<U>& t,int p,int q){
    int d=1<<p;
    if(q<6){
        int delta=(1<<q)-d;
        U m=H[p]&~H[q];
        for(U& v:t) {U x=(v^(v>>delta))&m; v^=x^(x<<delta);}
    } else {
        size_t h=size_t{1}<<(q-6);
        U m=H[p];
        for(size_t i=0;i<t.size();i+=2*h)
            for(size_t j=0;j<h;j++){
                U a=t[i+j],b=t[i+j+h];
                t[i+j]=(a&~m)|((b&~m)<<d);
                t[i+j+h]=(b&m)|((a&m)>>d);
            }
    }
}
int main(int argc,char**argv){
    if(argc!=4) return 2;
    int n=atoi(argv[1]), limit=atoi(argv[2]);
    int c=atoi(argv[3]); if(n<8||n>24||c<1||c>16)return 2;
    W N=W{1}<<n; U mask=N-1,lo[16],hi[16];
    for(int i=0;i<c;i++)if(!(cin>>hex>>lo[i]>>hi[i]))return 2;
    auto parity=[&](U i){U x=mix(i,n,mask),y=mix((i+0x9e3779b97f4a7c15)&mask,n,mask); W out=0;for(int j=0;j<c;j++)out|=W(popcount((x&lo[j])^(y&hi[j]))&1)<<j;return out;};
    int target=parity(N/3);
    vector<U> truth(N/64);
    for(W i=0;i<N;i++)if(parity(i)==target) truth[i>>6]|=U{1}<<(i&63);
    vector<W> subsets;
    for(W s=63;s<N;) {
        subsets.push_back(s); W a=s&-s,b=s+a;s=b|(((s^b)>>2)/a);
        if(limit && (int)subsets.size()>=limit) break;
    }
    int bestB=N,bestZ=N,bi=0,zi=0; W sB=0,sZ=0;
    #pragma omp parallel
    {
        vector<U> temp(truth.size());
        W capacity=1<<(n-5);
        vector<U> keys(capacity);vector<W> tags(capacity);
        W generation=0;
        #pragma omp for schedule(dynamic,8)
        for(size_t o=0;o<subsets.size();o++){
            generation++;W S=subsets[o],src=S&~W(63),dst=63&~S;
            copy(truth.begin(),truth.end(),temp.begin());
            array<int,6> label{0,1,2,3,4,5};
            while(src){
                int p=countr_zero(dst),q=countr_zero(src);
                label[p]=q;move_bits(temp,p,q);src&=src-1;dst&=dst-1;
            }
            array<int,6>b{},z{};
            for(U v:temp){
                W idx=((v*11400714819323198485ull)>>(64-(n-5)));
                while(tags[idx]==generation && keys[idx]!=v) idx=(idx+1)&(capacity-1);
                if(tags[idx]==generation)continue;
                tags[idx]=generation;keys[idx]=v;
                for(int i=0;i<6;i++){
                    b[i]+=bool((v^(v<<(1<<i)))&H[i]);
                    z[i]+=bool(v&H[i]);
                }
            }
            int B=*min_element(b.begin(),b.end()),Z=*min_element(z.begin(),z.end());
            #pragma omp critical
            {
                if(B<bestB){bestB=B;sB=S;bi=label[min_element(b.begin(),b.end())-b.begin()];}
                if(Z<bestZ){bestZ=Z;sZ=S;zi=label[min_element(z.begin(),z.end())-z.begin()];}
            }
        }
    }
    cout<<"{\"n\":"<<n<<",\"subsets\":"<<subsets.size()<<",\"min_ROBDD_edge\":"<<bestB
        <<",\"min_ZDD_edge\":"<<bestZ<<",\"OBDD_suffix\":"<<sB<<",\"ZDD_suffix\":"<<sZ<<",\"B_var\":"<<bi<<",\"Z_var\":"<<zi<<"}\n";
}

