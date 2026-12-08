#include "audit_core.hpp"

U circular(U x,U mask) {x&=mask;return std::min(x,(-x)&mask);}

int main(int argc,char** argv) try {
    if (argc!=2) throw std::runtime_error("literal directions_file");
    U rng=89314, cases=0, completions=0;
    for (int n:{12,16,20,24,28,64}) {
        std::vector<int> windows=n==64 ? std::vector<int>{4,7,10} : std::vector<int>{std::max(1,(30*n+32)/64/4)};
        for (int k:windows) {
            Audit a(n,k,argv[1]);
            U top_weight=I1<<a.bits;
            for (int sample=0;sample<80;++sample) {
                auto h=a.anchor(randword(rng)),l=a.anchor(randword(rng));
                auto value=[&](const Anchor& side,U t) {
                    return side.base+a.c1*(side.a1^t)+a.c2*(side.a2^t)+top_weight*t;
                };
                if (sample%5!=0) {
                    U off=value(h,randword(rng)&a.d)-value(l,randword(rng)&a.d)-G;
                    U endpoint=(sample&1 ? a.W : -a.W) + (sample%4==1) - (sample%4==2);
                    h.base+=endpoint-off;
                }
                bool coupled=false,full=false;
                for (int i=0;i<=a.d;++i) for (int j=0;j<=a.d;++j) {
                    U delta=value(h,i)-value(l,j)-G;
                    coupled |= circular(delta,a.mm)<=a.W;
                    full |= circular(delta,a.f.m)<=a.W;
                    ++completions;
                }
                U prev=a.work.coupled,axes=a.work.passes.back();
                bool got=a.screen(h,l);
                if (got!=full || (a.work.coupled>prev)!=coupled || (coupled && axes==a.work.passes.back()))
                    throw std::runtime_error("literal completion disagreement");
                ++cases;
            }
        }
    }
    std::cout<<"{\"pairs\":"<<cases<<",\"literal_completion_pairs\":"<<completions<<",\"disagreements\":0}\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
