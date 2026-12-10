#pragma once
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>

// For each visible low residue and displacement modulo 1024, store inclusive ranges of its signed quotient.
struct Displacements {
    std::array<std::uint16_t,31744> ids;
    std::array<std::uint16_t,244> starts;
    struct Interval { std::int32_t lo,hi; };
    std::array<Interval,1350> ranges;
    explicit Displacements(const std::string& path) {
        std::ifstream f(path,std::ios::binary);
        std::array<std::uint32_t,3> sizes{};
        auto read=[&](auto& arr){return bool(f.read(reinterpret_cast<char*>(arr.data()),sizeof(arr)));};
        if(!read(sizes)||sizes!=std::array<std::uint32_t,3>{ids.size(),starts.size(),ranges.size()}||
           !read(ids)||!read(starts)||!read(ranges)||f.peek()!=EOF)throw std::runtime_error("invalid displacement.bin");
    }
    unsigned key(unsigned f, unsigned x, unsigned low) const {
        return ids[((f-1+(x&(f-1)))<<10)|(low&1023)];
    }
    template<class Counter> bool accepts(unsigned f,unsigned x,std::uint64_t delta, Counter& reads) const {
        // Every physical delta is in [-23610424336,25781699552].
        if(delta+23610424336ull>49392123888ull)return false;
        auto z=(std::int64_t(delta)>>10);
        unsigned id=key(f,x,unsigned(delta));
        auto past=starts[id+1];reads+=6;
        for(unsigned j=starts[id];j<past;++j){
            reads+=8;
            if(z<ranges[j].lo)return false;
            if(z<=ranges[j].hi)return true;
        }
        return false;
    }
};
