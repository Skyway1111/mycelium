// Binary functions on a fiber are packed over its actual vertices.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using Word = uint64_t;
using Column = std::vector<Word>;

struct Basis {
    std::vector<Column> pivots;
    int rank = 0;
    explicit Basis(int points) : pivots(points) {}
    int insert(Column& c) {
        for (int i = int(c.size())-1; i >= 0; --i) {
            while (c[i]) {
                int bit = i*64 + 63-std::countl_zero(c[i]);
                auto& row = pivots[bit];
                if (row.empty()) {
                    row.assign(c.begin(), c.begin()+i+1);
                    ++rank;
                    return bit;
                }
                for (int j=0; j<=i; ++j) c[j] ^= row[j];
            }
        }
        return -1;
    }
    int residual(const std::vector<Column>& syndrome) {
        if (rank == int(pivots.size())) return 0;
        std::vector<int> added;
        for (auto col : syndrome) {
            auto at = insert(col);
            if (at >= 0) added.push_back(at);
        }
        for (auto at : added) pivots[at].clear();
        rank -= added.size();
        return added.size();
    }
};

struct Entry { int fibers=0, vertices=0, largest=0; };
using Metrics = std::map<std::pair<std::string,int>,Entry>;

void measure(Metrics& h, const std::string& name, int value, int m) {
    auto& e = h[{name,value}];
    ++e.fibers;
    e.vertices += m;
    e.largest = std::max(e.largest,m);
}

void inspect(const uint32_t* x, const Word* y, int m, int n, int d, int p, Metrics& h) {
    int words=(m+63)/64;
    if (m==1 || m==2) {
        int rank=(m==2 && y[0]!=y[1]);
        measure(h,"degree",rank,m);
        measure(h,"affine_span",rank,m);
        for (const char* metric : {"unary_defect","pair_defect","proper_defect"})
            measure(h,metric,0,m);
        return;
    }
    std::vector<Column> vars(d,Column(words)), syn(n,Column(words));
    for (int i=0; i<m; ++i) {
        Word bit=Word(1)<<(i%64);
        for (auto v=x[i]; v; v&=v-1) vars[std::countr_zero(v)][i/64] |= bit;
        for (auto v=y[i]; v; v&=v-1) syn[std::countr_zero(v)][i/64] |= bit;
    }
    Column one(words,~Word(0));
    if (m%64) one.back() = (Word(1)<<(m%64))-1;
    Basis rm(m);
    rm.insert(one);
    int defect=rm.residual(syn);
    measure(h,"affine_span",defect,m);
    int degree=0;
    struct Monomial { Column values; int last; };
    std::vector<Monomial> level{{one,-1}};
    // Retain independent monomials. In graded lex order a dependent monomial's
    // multiples are reducible to earlier monomials (Boolean powers are idempotent).
    while (defect) {
        ++degree;
        if (degree>d) throw std::runtime_error("interpolation failed");
        std::vector<Monomial> next;
        for (const auto& mono : level) {
            for (int j=mono.last+1; j<d; ++j) {
                Column val(words);
                for (int k=0;k<words;++k) val[k]=mono.values[k]&vars[j][k];
                auto reduced=val;
                if (rm.insert(reduced)>=0) next.push_back({std::move(val),j});
                if (rm.rank==m) break;
            }
            if (rm.rank==m) break;
        }
        level=std::move(next);
        defect=rm.residual(syn);
    }
    measure(h,"degree",degree,m);
    Basis tables(m);
    std::vector<uint32_t> listmask(p);
    for (int j=0;j<p;++j)
        listmask[j]=(1u<<((j+1)*d/p))-(1u<<(j*d/p));
    auto table_cols=[&](int arity) {
        if (tables.rank==m) return;
        for (int subset=1;subset<(1<<p);++subset) {
            if (std::popcount(unsigned(subset))!=arity) continue;
            uint32_t mask=0;
            for (int j=0;j<p;++j) if (subset&(1<<j)) mask|=listmask[j];
            std::vector<std::pair<uint32_t,int>> vals(m);
            for (int i=0;i<m;++i) vals[i]={x[i]&mask,i};
            std::sort(vals.begin(),vals.end());
            for (int i=0;i<m;) {
                auto tag=vals[i].first;
                Column col(words);
                do {
                    int z=vals[i++].second;
                    col[z/64] |= Word(1)<<(z%64);
                } while (i<m && vals[i].first==tag);
                tables.insert(col);
                if (tables.rank==m) return;
            }
        }
    };
    table_cols(1);
    measure(h,"unary_defect",tables.residual(syn),m);
    table_cols(2);
    measure(h,"pair_defect",tables.residual(syn),m);
    table_cols(p-1);
    measure(h,"proper_defect",tables.residual(syn),m);
}

template<class T> std::vector<T> read(int n) {
    std::vector<T> v(n);
    if (!std::cin.read(reinterpret_cast<char*>(v.data()),n*sizeof(T)))
        throw std::runtime_error("truncated dataset");
    return v;
}

int main(int argc,char** argv) {
    if (argc!=5 || std::endian::native!=std::endian::little) return 2;
    int d=std::stoi(argv[1]), p=std::stoi(argv[2]), n=std::stoi(argv[3]), f=std::stoi(argv[4]);
    auto pop=read<uint32_t>(f);
    auto x=read<uint32_t>(1<<d);
    auto y=read<Word>(1<<d);
    Metrics hist;
    int i=0;
    for (int m : pop) {
        if (i+m>(1<<d)) return 2;
        inspect(x.data()+i,y.data()+i,m,n,d,p,hist);
        i+=m;
    }
    if (i!=(1<<d)) return 2;
    for (auto& [key,e] : hist)
        std::cout<<key.first<<' '<<key.second<<' '<<e.fibers<<' '<<e.vertices<<' '<<e.largest<<'\n';
}
