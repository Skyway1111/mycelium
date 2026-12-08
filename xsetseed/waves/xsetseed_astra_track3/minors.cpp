#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <immintrin.h>
#include <vector>
using namespace std;
using U=uint64_t;
static int rank2(const vector<uint8_t>& a,int sz,int nc) {
    int words=(nc+63)/64;
    vector<U> v(sz*words);
    for(int i=0;i<sz;i++) for(int j=0;j<nc;j++) v[i*words+(j>>6)]|=U(a[i*nc+j])<<(j&63);
    int r=0;
    for(int j=0;j<nc && r<sz;j++) {
        int w=j>>6;U bit=U{1}<<(j&63);
        int i=r;while(i<sz && !(v[i*words+w]&bit)) i++;
        if(i==sz) continue;
        for(int s=w;s<words;s++) swap(v[i*words+s],v[r*words+s]);
        for(int k=r+1;k<sz;k++) if(v[k*words+w]&bit)
            for(int s=w;s<words;s++) v[k*words+s]^=v[r*words+s];
        r++;
    }
    return r;
}
template<int p> static int rankp(const vector<uint8_t>& a,int sz,int nc) {
    vector<uint16_t> v(a.begin(),a.end());
    static const auto inv=[] {
        array<int,p> a{};for(int i=1;i<p;i++) for(int j=1;j<p;j++) if(i*j%p==1) a[i]=j;
        return a;
    }();
    int r=0;
    for(int j=0;j<nc && r<sz;j++) {
        int i=r;while(i<sz && !v[i*nc+j]) i++;
        if(i==sz) continue;
        if(i!=r) swap_ranges(v.begin()+i*nc+j,v.begin()+(i+1)*nc,v.begin()+r*nc+j);
        int d=inv[v[r*nc+j]];
        for(int k=r+1;k<sz;k++) {
            int w=(p-v[k*nc+j])*d%p;
            if(w) for(int s=j+1;s<nc;s++) v[k*nc+s]=(v[k*nc+s]+w*v[r*nc+s])%p;
        }
        r++;
    }
    return r;
}
extern "C" int minor(const uint8_t* f,int n,unsigned S,int b,int c,bool exact_square) {
    unsigned T=((1u<<n)-1)^S;
    int R=1<<b,C=1<<c;
    vector<unsigned> off(C);
    for(int j=0;j<C;j++)off[j]=_pdep_u32(j,T);
    vector<uint8_t> a(R*C);
    for(int i=0;i<R;i++){
        unsigned u=_pdep_u32(i,S);
        for(int j=0;j<C;j++) a[i*C+j]=f[u|off[j]];
    }
    int lower=rank2(a,R,C);
    if(lower<R && exact_square) lower=max(lower,rankp<17>(a,R,C));
    if(lower<R && exact_square) lower=max(lower,rankp<5>(a,R,C));
    return lower;
}

extern "C" int window_min(const uint8_t* table,int a) {
    int n=2*a, lower=1<<a;
    #pragma omp parallel for reduction(min:lower) schedule(dynamic,32)
    for(unsigned s=1;s<(1u<<(n-1));s++) if(popcount(s)==a) {
        lower=min(lower,minor(table,n,s,a,a,false));
    }
    return lower;
}
