#pragma once
#include <immintrin.h>
struct SliceKey{U path;I low_right,delta,death;};
struct SliceCounter{
    const Matrix& B;std::vector<SliceKey> keys;
    std::array<std::array<int,256>,8> earliest;
    SliceCounter(const Matrix& B):B(B){
        for(int j=0;j<8;j++)for(int a=0;a<256;a++){
            int death=65;
            for(int i=0;i<64;i++){int p=B.piv[i];if(p/8==j && ((a>>(p%8))&1))death=std::min(death,1+std::max(i,p));}
            earliest[j][a]=death;
        }
    }
    void add(U w,U y){
        static const Mix f(64);
        U raw=f.unw(w),fail=B.fail(K2*w,K2*y);
        int d=65;for(int j=0;j<8;j++)d=std::min(d,earliest[j][(fail>>(8*j))&255]);
        U key=_pdep_u64(rev(w)&0xffffffff,0xaaaaaaaaaaaaaaaaull)|_pdep_u64(rev(y)&0xffffffff,0x5555555555555555ull);
        keys.push_back({key,I(y),I(f.middle(raw+G)-f.middle(raw)),I(d)});
    }
    void write(I anchor,I selector){
        std::sort(keys.begin(),keys.end(),[](auto&a,auto&b){return a.low_right!=b.low_right?a.low_right<b.low_right:a.path<b.path;});
        for(int m:{0,8,12,16,20}){
            std::vector<I> last(1<<m,~I(0));
            std::array<int64_t,67> phys{},vis{},acc{};
            for(I j=0;j<keys.size();j++){
                auto &x=keys[j];I &p=last[x.delta&mask(m)];int start=32;
                if(p!=~I(0) && keys[p].low_right==x.low_right)start=33+std::countl_zero(keys[p].path^x.path)/2;
                assert(start<=64);p=j;phys[start]++;
                if(start<=int(x.death)){vis[start]++;vis[x.death+1]--;}
                if(start<int(x.death)){acc[start]++;acc[x.death]--;}
            }
            for(int k=32;k<=64;k++){
                phys[k]+=phys[k-1];vis[k]+=vis[k-1];acc[k]+=acc[k-1];
                std::cout<<anchor<<','<<selector<<','<<keys.size()<<','<<m<<','<<(k-32)<<','<<phys[k]<<','<<vis[k]<<','<<acc[k]<<'\n';
            }
        }
        keys.clear();
    }
};

