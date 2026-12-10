#include "../xsetseed_astra_w2_invgraph/common.hpp"
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

struct Table {
    U q,mask;
    int shift;
    std::vector<U> edges,values;
    std::vector<unsigned> starts;
    U lookup(U v) const {
        U x=(q*v)&mask;
        unsigned i=starts[x>>shift];
        while(edges[i+1]<=x) ++i;
        return values[i];
    }
};

int main(int argc,char** argv) {
    if(argc!=2) return 2;
    std::ifstream f(argv[1]);
    for(std::string line;std::getline(f,line);) {
        std::istringstream in(line);
        int n,k;in>>n>>k;
        if(n>28)continue;
        if(k<1 || k>3 || n<12) throw std::runtime_error("unsupported direct check");
        U inverse=I1;
        if(const char* word=std::getenv("BITLIFT_K1")) {
            U value=std::stoull(word,nullptr,0);
            if(!(value&1))throw std::runtime_error("even multiplier");
            inverse=inv(value);
        }
        Model model(n);
        int bits=n-k,b=model.b, low=bits-2*b, bins=std::min(14,bits);
        U m=U(1)<<bits,d=mask(k),w=2*mask(n-model.a);
        U c1=inverse<<(bits-b),c2=inverse<<low;
        auto centered=[&](U x)->long long {return (long long)((x+m/2)&(m-1))-(long long)(m/2);};
        std::vector<Table> axes;
        for(U q;in>>q;) {
            std::vector<std::pair<long long,long long>> spans;
            for(U g=0;g<=d;g++) {
                long long lo=INT64_MAX,hi=INT64_MIN;
                for(U x=0;x<=d;x++) {
                    long long z=centered(q*c2)*(long long)g;
                    for(int j=0;j<k;j++) if((x>>j)&1) {
                        auto neg=(g>>j)&1;
                        z+=axes.size()<3 ? (centered(q*c1)+(neg?-1:1)*centered(q*c2))*(1ll<<j):
                              centered((q*(neg?c1-c2:c1+c2))<<j);
                    }
                    lo=std::min(lo,z);hi=std::max(hi,z);
                }
                spans.emplace_back(lo,hi);
            }
            std::map<U,U> events{{0,0},{m,0}};
            for(U h=0;h<=d;h++)for(U l=0;l<=d;l++) {
                U bit=U(1)<<(h*(d+1)+l);
                long long left=spans[l].first-spans[h].second-(long long)(q*w);
                long long right=spans[l].second-spans[h].first+(long long)(q*w);
                if(right-left>=(long long)m-1){events[0]^=bit;continue;}
                U a=U(left)&(m-1),z=U(right)&(m-1);
                if(a>z)events[0]^=bit;
                events[a]^=bit;events[z+1]^=bit;
            }
            Table t{q,m-1,bits-bins,{},{},{}};
            U val=0;
            for(auto [x,bits_at]:events){val^=bits_at;t.edges.push_back(x);t.values.push_back(val);}
            unsigned pos=0;
            for(U j=0;j<(U(1)<<bins);j++){
                while(t.edges[pos+1]<=(j<<t.shift))++pos;
                t.starts.push_back(pos);
            }
            axes.push_back(std::move(t));
        }
        U h=U(1)<<(b-k),p=U(1)<<(n-b);
        std::vector<U> words,weights(p);
        for(U x=0;x<(U(1)<<low);x++)for(U y=0;y<h;y++)
            words.push_back(inverse*(x+(y<<(n-2*b))));
        for(U x:words)for(U y:words)++weights[(x-y-G)&(p-1)];
        U card[2]{},target[2]{};
        for(U v=0;v<m;v++) {
            U pairs=~U(0)>>(64-((d+1)*(d+1)));
            for(int j=0;j<3;j++)pairs&=axes[j].lookup(v);
            int cnt=std::popcount(pairs);card[0]+=cnt;target[0]+=cnt*weights[v&(p-1)];
            for(size_t j=3;j<axes.size() && pairs;j++)pairs&=axes[j].lookup(v);
            cnt=std::popcount(pairs);card[1]+=cnt;target[1]+=cnt*weights[v&(p-1)];
        }
        std::cout<<n<<" "<<card[0]<<" "<<card[1]<<" "<<target[0]<<" "<<target[1]<<"\n"<<std::flush;
    }
}
