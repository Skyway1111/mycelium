#pragma once
#include <bit>
#include <cstdint>
#ifndef SIMD_LOG
#define SIMD_LOG 0
#endif
struct Slice {
    static constexpr int log_columns=6+SIMD_LOG, blocks=1<<SIMD_LOG;
    using Vector=uint64_t __attribute__((vector_size(8*blocks)));
    Vector w{};
    Slice()=default;
    Slice(uint64_t value){w+=value;}
    friend Slice operator&(Slice a,Slice b){a.w&=b.w;return a;}
    friend Slice operator|(Slice a,Slice b){a.w|=b.w;return a;}
    friend Slice operator^(Slice a,Slice b){a.w^=b.w;return a;}
    friend Slice operator~(Slice a){a.w=~a.w;return a;}
    Slice& operator&=(Slice b){w&=b.w;return *this;}
    explicit operator bool()const{uint64_t r=0;for(int i=0;i<blocks;i++)r|=w[i];return r!=0;}
    int count()const{int n=0;for(int i=0;i<blocks;i++)n+=std::popcount(w[i]);return n;}
};
