#include "audit_core.hpp"

int main(int argc,char** argv) try {
    if (argc!=7) throw std::runtime_error("audit n k slice_bits regular|singular rng_seed directions_file");
    int n=std::stoi(argv[1]),k=std::stoi(argv[2]),p=std::stoi(argv[3]);
    bool singular=std::string(argv[4])=="singular";
    U rng=std::stoull(argv[5]);
    int b=(27*n+32)/64;
    if (n<12||n>64||k<1||k>10||k>n-2*b||k>=b||p<2*k||p>n||p>=63)
        throw std::runtime_error("unsupported experimental dimensions");
    Audit a(n,k,argv[6]);
    auto x=random_matrix(n,rng),y=random_matrix(n,rng);
    Basis rows{};
    for (int j=0;j<n;++j) rows[j]={singular && j<2 ? 0:x.col[j], singular && (j==2||j==3) ? 0:y.col[j]};
    Split split(n,k,rows);
    U plant=randword(rng)&a.f.m;
    Pair root={a.f.f(plant+G),a.f.f(plant)};
    root=root^at(split.axes,randword(rng)&mask(p));
    int count=1<<(k-split.shared);
    std::vector<Pair> l(count),h(count),sh(1<<split.shared);
    for (int i=0;i<count;++i) {l[i]=at(split.axes,U(i)<<split.shared);h[i]=at(split.axes,U(i)<<k);}
    for (size_t i=0;i<sh.size();++i) sh[i]=at(split.axes,i);
    Counts hits,reference;
    U blocks=1ull<<(p-split.inner);
    for (U block=0;block<blocks;++block) {
        Pair base=root^at(split.axes,block<<split.inner);
        std::vector<Anchor> left;
        for (auto v:l) left.push_back(a.anchor(base.l^v.l));
        for (auto z:h) {
            auto high=a.anchor(base.h^z.h);
            for (int i=0;i<count;++i) {
                if (!a.screen(high,left[i])) continue;
                for (auto common:sh) {
                    ++a.work.leaves;
                    Pair actual=base^z^l[i]^common;
                    U u=a.f.u(actual.l);
                    if (a.f.f(u+G)==actual.h) hits.push_back(u);
                }
            }
        }
    }
    Pair point=root;
    U size=1ull<<p;
    if (p==n) {
        // Full-domain oracle scans seeds and checks membership in the affine graph.
        for (U u=0;u<size;++u) {
            U hi=lin(x.inverse,a.f.f(u+G)^root.h),lo=lin(y.inverse,a.f.f(u)^root.l);
            bool ok=singular ? !(hi&3) && !(lo&12) && !((hi^lo)&~15ull) : hi==lo;
            if (ok) reference.push_back(u);
        }
    } else {
        for (U i=0;i<size;++i) {
            U u=(a.f.u(point.h)-G)&a.f.m;
            if (a.f.f(u)==point.l) reference.push_back(u);
            if (i+1<size) point=point^split.axes[std::countr_zero(i+1)];
        }
    }
    std::sort(hits.begin(),hits.end());std::sort(reference.begin(),reference.end());
    if (hits!=reference || !std::binary_search(hits.begin(),hits.end(),plant)) throw std::runtime_error("solution mismatch");
    auto& w=a.work;
    std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"p\":"<<p<<",\"family\":\""<<argv[4]<<"\",\"seed\":"<<argv[5]
        <<",\"shared\":"<<split.shared<<",\"anchors\":"<<w.anchors<<",\"pairs\":"<<w.pairs
        <<",\"axis_tests\":"<<w.directions<<",\"projection_survivors\":[";
    for (size_t j=0;j<w.passes.size();++j) std::cout<<(j?",":"")<<w.passes[j];
    std::cout<<"],\"center_table\":"<<a.centers.size()<<",\"searches\":"<<w.lookups<<",\"centers_visited\":"<<w.centers
        <<",\"dp_steps\":"<<w.dp_steps<<",\"hull_pairs\":"<<w.hull<<",\"coupled_pairs\":"<<w.coupled
        <<",\"ideal_pairs\":"<<w.full<<",\"verified_leaves\":"<<w.leaves<<",\"solutions\":[";
    for (size_t i=0;i<hits.size();++i) std::cout<<(i?",":"")<<hits[i];
    std::cout<<"]}\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
