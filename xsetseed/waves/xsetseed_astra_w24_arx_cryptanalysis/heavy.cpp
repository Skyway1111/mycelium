#include "transforms.hpp"
#include <string>

void certified(int n,bool shifted) {
    Mix m(n);int N=1<<n;std::vector<uint32_t> p(N);
    for(int u=0;u<N;++u) {
        if(shifted)p[m.f(u)]=m.f((u+G)&m.mask);
        else p[u]=m.f(u);
    }
    std::vector<int32_t> work(N);
    int best=0,alpha=0,beta=0;uint64_t count=0;
    auto row=[&](int b){
        for(int i=0;i<N;++i)work[i]=1-2*int(parity(p[i]&b));
        walsh(work.data(),N);
        auto v=maximum(work,1);
        if(v.value>best){best=v.value;alpha=v.mask;beta=b;count=0;}
        if(v.value==best)count+=v.count;
    };
    for(int b=1;b<=15;++b)row(b);
    std::cout<<"heavy-start "<<n<<" "<<shifted<<" "<<best<<std::endl;
    // The autocorrelations give the total squared Walsh weight of every
    // restriction alpha|V. Absolute values upper-bound all of them at once.
    std::vector<uint64_t> sums(N,N);
    std::vector<uint32_t> subspace{0};
    Basis independent;
    std::mt19937_64 rng(0x89300ULL+n);
    std::vector<int> candidates;
    for(int k=1;k<=18;++k) {
        uint32_t direction;
        do{direction=rng() & m.mask;}while(!independent.add(direction));
        int half=subspace.size();
        for(int t=0;t<half;++t) {
            int d=subspace[t]^direction;
            subspace.push_back(d);
            std::fill(work.begin(),work.end(),0);
            int bit=d&-d;
            for(int s=0;s<N;s+=2*bit)for(int x=s;x<s+bit;++x)work[p[x]^p[x^d]]+=2;
            walsh(work.data(),N);
            for(int b=16;b<N;++b)sums[b]+=std::abs(work[b]);
        }
        uint64_t threshold=uint64_t(best)*best*subspace.size()/N;
        candidates.clear();
        for(int b=16;b<N;++b)if(sums[b]>=threshold)candidates.push_back(b);
        std::cout<<"heavy-cut "<<n<<" "<<shifted<<" "<<k<<" "<<candidates.size()<<std::endl;
        if(candidates.size()<=256 || candidates.size()<subspace.size())break;
        assert(k<n);
    }
    for(int b:candidates)row(b);
    int check=0;for(int x=0;x<N;++x)check+=1-2*int(parity(x&alpha)^parity(p[x]&beta));
    assert(std::abs(check)==best);
    std::cout<<"heavy-result "<<n<<" "<<shifted<<" "<<best<<" "<<count<<" "<<std::hex<<alpha<<" "<<beta<<std::dec<<std::endl;
}
int main(int argc,char**argv){
    if(argc!=3)return 2;
    certified(std::stoi(argv[1]),std::stoi(argv[2]));
}
