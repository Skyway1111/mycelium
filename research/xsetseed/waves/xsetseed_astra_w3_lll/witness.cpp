#include "../xsetseed_astra_w2_invgraph/common.hpp"
#include <iostream>
#include <fstream>
#include <filesystem>
#include <unordered_set>
struct E{U v;unsigned i;bool operator<(const E& o)const{return v<o.v;}};
int main(){
    auto root=std::filesystem::canonical("/proc/self/exe").parent_path();
    std::ifstream f(root/"../xsetseed_astra_comb4/D36.bin",std::ios::binary);
    std::vector<unsigned char> dict((std::istreambuf_iterator<char>(f)),{});
    if(dict.size()!=1490984)return 2;
    constexpr U W=(1ull<<35)-2;
    Model model(64);
    for(int k=4;k<=10;++k){
        constexpr unsigned N=1024;U seed=812;
        std::vector<E> l,h;
        auto build=[&](std::vector<E>& v){
            for(unsigned i=0;i<N;++i){
                U low=randword(seed)&mask(64-k);
                for(U t=0;t<(1ull<<k);++t)v.push_back({model.unshift(low|(t<<(64-k)),27)*I1,i});
            }
            std::sort(v.begin(),v.end());
        };
        build(l);build(h);
        std::unordered_set<U> interval,support,exact;
        U raw=0,bdd=0;
        for(auto e:h){
            U lo=e.v-G-W,hi=e.v-G+W;
            auto emit=[&](U a,U b){
                for(auto it=std::lower_bound(l.begin(),l.end(),E{a,0});it!=l.end()&&it->v<=b;++it){
                    ++raw;U id=U(e.i)*N+it->i;interval.insert(id);
                    U d=(e.v-it->v)&mask(36);auto ri=dict[40+59*16384+(d>>17)];
                    if(!((dict[40+ri*16384+((d&mask(17))>>3)]>>(d&7))&1))continue;
                    ++bdd;support.insert(id);
                    if(model.unshift(e.v,30)-model.unshift(it->v,30)==G)exact.insert(id);
                }
            };
            if(lo<=hi)emit(lo,hi);else{emit(0,hi);emit(lo,~0ull);}
        }
        std::cout<<"{\"k\":"<<k<<",\"anchor_pairs\":"<<U(N)*N<<",\"completions_per_anchor\":"<<(1<<k)
            <<",\"interval_witnesses\":"<<raw<<",\"support_witnesses\":"<<bdd<<",\"interval_pairs\":"<<interval.size()
            <<",\"support_pairs\":"<<support.size()<<",\"exact_pairs\":"<<exact.size()<<"}\n";
    }
}

