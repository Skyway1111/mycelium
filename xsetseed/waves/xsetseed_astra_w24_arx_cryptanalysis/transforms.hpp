#pragma once
#include "common.hpp"

template<class T> void walsh(T* v, size_t length) {
    // Finish cache-sized independent chunks before crossing chunk boundaries.
    constexpr size_t block=8192;
    size_t part=std::min(length,block);
    for (size_t off=0;off<length;off+=part)
        for(size_t h=1;h<part;h*=2)
            for(size_t s=off;s<off+part;s+=2*h)
                for(size_t j=s;j<s+h;++j) {
                    T a=v[j],b=v[j+h]; v[j]=a+b; v[j+h]=a-b;
                }
    for(size_t h=part;h<length;h*=2)
        for(size_t s=0;s<length;s+=2*h)
            for(size_t j=s;j<s+h;++j) {T a=v[j],b=v[j+h];v[j]=a+b;v[j+h]=a-b;}
}
template<class T> void mobius(std::vector<T>& v) {
    size_t length=v.size(), part=std::min(length,size_t(8192));
    for(size_t off=0;off<length;off+=part)
        for(size_t h=1;h<part;h*=2)
            for(size_t s=off;s<off+part;s+=2*h)
                for(size_t j=s;j<s+h;++j) v[j+h]^=v[j];
    for(size_t h=part;h<length;h*=2)
        for(size_t s=0;s<length;s+=2*h)
            for(size_t j=s;j<s+h;++j) v[j+h]^=v[j];
}
struct Maximum { int value=0, mask=0, count=0; };
Maximum maximum(const std::vector<int32_t>& v,int start=0) {
    Maximum z;
    for(int i=start;i<int(v.size());++i) {
        int a=std::abs(v[i]);
        if(a>z.value) z={a,i,1};
        else if(a==z.value) ++z.count;
    }
    return z;
}
