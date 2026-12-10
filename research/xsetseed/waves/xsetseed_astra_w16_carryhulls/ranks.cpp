// Exact ranks of restricted Boolean monomial evaluations on each carry fiber.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <vector>

using Column = std::vector<uint64_t>;

int feature_rank(const uint32_t* ids, int size, int d, int degree) {
    if (size<=2) return size;
    int words=(size+63)/64;
    std::vector<Column> vars(d,Column(words)), pivot(size);
    Column one(words,~uint64_t(0));
    if (size%64) one.back()=(uint64_t(1)<<(size%64))-1;
    for (int i=0;i<size;++i)
        for (auto v=ids[i];v;v&=v-1)
            vars[std::countr_zero(v)][i/64] |= uint64_t(1)<<(i%64);
    int rank=0;
    auto insert=[&](Column col) {
        for (int j=words-1;j>=0;--j) {
            while (col[j]) {
                auto& p=pivot[64*j+63-std::countl_zero(col[j])];
                if (p.empty()) {
                    p.assign(col.begin(),col.begin()+j+1);
                    ++rank;
                    return;
                }
                for (int k=0;k<=j;++k) col[k]^=p[k];
            }
        }
    };
    insert(one);
    auto visit=[&](auto&& self,const Column& parent,int next,int k)->void {
        for (int i=next;i<=d-k && rank<size;++i) {
            Column col(words);
            for (int j=0;j<words;++j) col[j]=parent[j]&vars[i][j];
            if (k==1) insert(std::move(col));
            else self(self,col,i+1,k-1);
        }
    };
    for (int k=1;k<=degree && rank<size;++k) visit(visit,one,0,k);
    return rank;
}

int main(int argc,char** argv) {
    if (argc!=4 || std::endian::native!=std::endian::little) return 2;
    int d=std::stoi(argv[1]), degree=std::stoi(argv[2]), f=std::stoi(argv[3]);
    std::vector<uint32_t> sizes(f), ids(1u<<d);
    std::cin.read(reinterpret_cast<char*>(sizes.data()),4*f);
    std::cin.read(reinterpret_cast<char*>(ids.data()),4*ids.size());
    if (!std::cin) return 3;
    uint64_t total=0, sum=0;
    unsigned i=0, defective=0;
    for (int size:sizes) {
        int rank=feature_rank(ids.data()+i,size,d,degree);
        total+=rank;
        sum+=uint64_t(size)*rank;
        defective+=rank<size;
        i+=size;
    }
    if (i!=ids.size()) return 4;
    std::cout<<total<<','<<sum<<','<<defective<<'\n';
}
