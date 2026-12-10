#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <unordered_set>
#include <vector>
using namespace std;
using word=uint64_t;
struct VecHash {
    size_t operator()(const vector<word>& a) const {
        word v=14695981039346656037ull;
        for (word x:a) v=(v^x)*1099511628211ull;
        return v;
    }
};
const word highbits[] = {0xaaaaaaaaaaaaaaaaull,0xccccccccccccccccull,
                         0xf0f0f0f0f0f0f0f0ull,0xff00ff00ff00ff00ull,
                         0xffff0000ffff0000ull,0xffffffff00000000ull};

extern "C" void edge(const uint8_t* f,int n,unsigned S,const unsigned* models,int count,int* B,int* Z) {
    int r=popcount(S), H=1<<(n-r), L=1<<r, blocks=(L+63)/64;
    fill(B,B+r,0); fill(Z,Z+r,0);
    vector<word> a(size_t(H)*blocks,0);
    unsigned T=((1u<<n)-1)^S;
    if (count < (1<<n)/3) {
        for(int i=0;i<count;i++) {
            unsigned x=models[i], j=_pext_u32(x,S);
            a[size_t(_pext_u32(x,T))*blocks+(j>>6)] |= word{1}<<(j&63);
        }
    } else {
        vector<unsigned> cols(L);
        for(int j=0;j<L;j++) cols[j]=_pdep_u32(j,S);
        for(int h=0;h<H;h++) {
            unsigned base=_pdep_u32(h,T);
            for(int block=0;block<blocks;block++){
                word v=0;
                for(int j=0;j<min(64,L);j++)
                    v|=word(f[base|cols[block*64+j]])<<j;
                a[size_t(h)*blocks+block]=v;
            }
        }
    }
    auto add=[&](const word* aa) {
        for(int i=0;i<r;i++) {
            bool diff=false,one=false;
            if (i<6) {
                int sh=1<<i;
                for(int j=0;j<blocks && !(diff && one);j++){
                    word v=aa[j], mask=highbits[i];
                    diff |= ((v^(v<<sh))&mask)!=0;
                    one |= (v&mask)!=0;
                }
            } else {
                int sh=1<<(i-6);
                for(int j=0;j<blocks && !(diff && one);j++) if(j&sh) {
                    diff |= aa[j]!=aa[j-sh];
                    one |= aa[j]!=0;
                }
            }
            B[i]+=diff; Z[i]+=one;
        }
    };
    if (blocks==1) {
        unordered_set<word> seen; seen.reserve(min(H,count+1));
        for(word v:a) if (v && seen.insert(v).second) add(&v);
    } else {
        unordered_set<vector<word>,VecHash> seen; seen.reserve(min(H,count+1));
        for(int h=0;h<H;h++) {
            auto here=a.begin()+size_t(h)*blocks;
            if(any_of(here,here+blocks,[](word v){return v!=0;}) &&
               seen.emplace(here,here+blocks).second) add(&*here);
        }
    }
}

