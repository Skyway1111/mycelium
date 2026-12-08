// One reciprocal grid per distinct pattern of merged runs.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
namespace archive {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#include "../xsetseed_astra_w18_universal_lll/reporter.cpp"
#pragma GCC diagnostic pop
}
using namespace archive;

struct Record {
    U phase;
    size_t category;
};

int main() try {
    int n, k, span, count;
    U k1, k2, stride, salt;
    int intervals;
    std::string family, target_kind;
    std::cin >> n >> k1 >> k2 >> stride >> k >> span >> salt >> family >> target_kind >> intervals;
    Mixer f{Model(n), k1, k2, stride, inv(k1), inv(k2)};
    const int cap = n-k, b = f.w.b, s = cap-2*b;
    const U erased = (mask(k)<<s) | (mask(k)<<(s+b));
    std::vector<std::pair<U,size_t>> classifier;
    size_t classes=1;
    for (int j=0; j<intervals; ++j) {
        U bits;
        std::cin >> bits;
        classifier.emplace_back(bits,classes);
        classes*=std::has_single_bit(bits)?2:3;
    }
    std::cin >> count;
    std::vector<WordGrid> grids;
    for (int i=0; i<count; ++i) {
        grids.emplace_back(cap);
        int axes;
        std::cin >> axes;
        for (int j=0; j<axes; ++j) {
            U q, radius;
            std::cin >> q >> radius;
            grids.back().add(q,radius);
        }
    }
    std::vector<size_t> schedule(classes*classes);
    for (auto& id : schedule) std::cin >> id;
    Observation obs(n,family,0,0,salt);
    if (!std::cin) throw std::runtime_error("incomplete mask chart");
    const bool audit = target_kind=="plant" || target_kind=="uniform";
    const U plant = randword(salt)&f.w.m;
    const U target = target_kind=="plant" ? obs(f.f(plant),f.f(plant+stride))
                   : audit ? randword(salt)&f.w.m : std::stoull(target_kind);
    Affine fiber;
    for (int i=0; i<n; ++i) {
        fiber.insert(obs.cols[0][i], {0,1ull<<i});
        fiber.insert(obs.cols[1][i], {1ull<<i,0});
    }
    if (int(fiber.null.size())!=n) throw std::runtime_error("observation rank");
    Basis basis{};
    std::copy(fiber.null.begin(),fiber.null.end(),basis.begin());
    Split split(n,k,basis);
    if (span<split.inner || span>n || span-split.inner>=64 || (audit && span==64) || (!audit && span!=n))
        throw std::runtime_error("invalid affine section");
    Pair root = fiber.solve(target);
    if (span<n && target_kind=="plant")
        root = Pair{f.f(plant+stride),f.f(plant)} ^ at(split.axes,randword(salt)&mask(span));
    const size_t side = size_t(1)<<(k-split.shared);
    std::vector<Pair> left(side),right(side),shared(size_t(1)<<split.shared);
    for (size_t i=0; i<side; ++i) {
        left[i]=at(split.axes,i<<split.shared);
        right[i]=at(split.axes,i<<k);
    }
    for (size_t i=0; i<shared.size(); ++i) shared[i]=at(split.axes,i);
    auto record=[&](U x) {
        const U w = (f.i2*x)&mask(cap);
        const U anchor = f.w.unshift(w,b)&mask(cap)&~erased;
        size_t category=0;
        for (auto [bits,axis]:classifier) {
            U value=(w>>s)&bits;
            category+=axis*(value==0?0:value==bits?1:2);
        }
        return Record{(f.i1*anchor)&mask(cap),category};
    };
    U checks=0, entries=0, marked=0;
    Words answers;
    using Bucket=std::map<WordGrid::Key,std::vector<size_t>>;
    using Index=std::map<std::pair<size_t,size_t>,Bucket>;
    std::vector<Record> l(side),r(side);
    for (U block=0; block<(1ull<<(span-split.inner)); ++block) {
        Pair base=root^at(split.axes,block<<split.inner);
        std::set<size_t> lc,rc;
        for (size_t i=0; i<side; ++i) {
            l[i]=record(base.l^left[i].l);
            r[i]=record(base.h^right[i].h);
            lc.insert(l[i].category);
            rc.insert(r[i].category);
        }
        Index index;
        // A direct comparison for a bounded private list has constant cost per posting.
        const bool small=side<=16;
        if (!small) {
            std::map<size_t,std::set<size_t>> required;
            for (auto a:lc) for (auto v:rc) required[a].insert(schedule[a*classes+v]);
            for (size_t i=0; i<side; ++i) for (auto g:required[l[i].category]) {
                index[{l[i].category,g}][grids[g].key(l[i].phase)].push_back(i);
                ++entries;
            }
        }
        for (size_t j=0; j<side; ++j) {
            U x=r[j].phase-stride;
            auto visit=[&](size_t i,size_t g) {
                if (!grids[g].passes(x-l[i].phase)) return;
                marked+=g!=0;
                for (Pair v:shared) {
                    Pair p=base^left[i]^right[j]^v;
                    U u=f.undo(p.l);
                    ++checks;
                    if (f.f(u+stride)==p.h) answers.push_back(u);
                }
            };
            if (small) {
                for (size_t i=0; i<side; ++i) visit(i,schedule[l[i].category*classes+r[j].category]);
            } else for (auto a:lc) {
                size_t g=schedule[a*classes+r[j].category];
                const auto& cells=index.at({a,g});
                grids[g].neighbors(grids[g].key(x),[&](const auto& key) {
                    auto p=cells.find(key);
                    if (p!=cells.end()) for (size_t i:p->second) visit(i,g);
                });
            }
        }
    }
    std::sort(answers.begin(),answers.end());
    if (!audit) { for (U u:answers) std::cout<<u<<'\n'; return 0; }
    Words expected;
    for (U i=0; i<(1ull<<span); ++i) {
        if (span==n) {
            if (obs(f.f(i),f.f(i+stride))==target) expected.push_back(i);
        } else {
            Pair p=root^at(split.axes,i);
            U u=(f.undo(p.h)-stride)&f.w.m;
            if (f.f(u)==p.l) expected.push_back(u);
        }
    }
    std::sort(expected.begin(),expected.end());
    if (answers!=expected) throw std::logic_error("sorted seed lists differ");
    std::cout<<checks<<','<<answers.size()<<','<<entries<<','<<marked<<'\n';
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
