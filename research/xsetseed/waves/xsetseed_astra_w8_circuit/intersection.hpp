// Finite-width physical flat enumeration, using the word types and mixer constants in census.cpp.
#include <random>

struct Projection {
    int n;
    std::array<std::array<U,256>,6> blocks{};
    Projection(int width,bool singular): n(width) {
        std::mt19937 rng(817+n);
        auto basis=[&](){
            std::vector<U> cols(n);
            for(int j=0;j<n;j++)cols[j]=U(1)<<j;
            for(int i=0;i<10*n;i++){
                int a=rng()%n,b=rng()%n;
                if(a!=b)cols[a]^=cols[b];
            }
            return cols;
        };
        auto left=basis(),right=singular?left:basis();
        if(singular){left.back()=0;right.front()=0;}
        for(int side=0;side<2;side++){
            auto& cols=side?right:left;
            for(int t=1;t<256;t++)for(int j=0;j<3;j++){
                int i=j*8+std::countr_zero(unsigned(t));
                blocks[3*side+j][t]=blocks[3*side+j][t&(t-1)]^(i<n?cols[i]:0);
            }
        }
    }
    U operator()(U pair) const {
        U a=pair&mask(n),b=pair>>n;
        return blocks[0][a&255]^blocks[1][(a>>8)&255]^blocks[2][a>>16]
             ^ blocks[3][b&255]^blocks[4][(b>>8)&255]^blocks[5][b>>16];
    }
};

int intersections(int n,bool singular){
    int a=(30*n+32)/64,b=(27*n+32)/64,q=(n-a)/2,p=n-q;
    U modmask=mask(n),k2=singular?taps:native;
    auto unshift=[&](U y,int shift){
        for(int step=shift;step<n;step*=2)y^=y>>step;
        return y;
    };
    auto inverse=[](U k){
        U v=1;
        for(int i=0;i<6;i++)v*=2-k*v;
        return v;
    };
    U inv1=inverse(k1),inv2=inverse(k2);
    auto raw=[&](U u){return u^(u>>a);};
    auto out=[&](U v){
        U y=v*k1&modmask;
        return ((y^(y>>b))*k2)&modmask;
    };
    auto pair=[&](U u){return out(raw(u))|(out(raw((u+stride)&modmask))<<n);};
    Projection M(n,singular);
    U target=singular?((stride>>17)&modmask):M(pair(seed&modmask));
    std::vector<U> expected,found,payload(n),pivot(n),kernel(n),kernel_basis(2*n);
    for(U u=0;u<=modmask;u++)if(M(pair(u))==target)expected.push_back(u);
    std::vector<std::vector<U>> bins(1<<q);
    std::vector<U> keys;
    U flats=0,candidates=0;
    for(U lo=0;lo<=mask(p);lo++){
        for(U z=0;z<=mask(q);z++){
            U v=lo|(z<<p),u=unshift(v,a),vh=raw((u+stride)&modmask),key=vh&mask(q);
            if(bins[key].empty())keys.push_back(key);
            bins[key].push_back(out(v)|(out(vh)<<n));
        }
        for(U key:keys){
            auto& xs=bins[key];
            // At most n directions per assigned group keeps this baseline's intersections small.
            for(size_t first=0;first<xs.size();first+=n+1){
                ++flats;
                std::fill(pivot.begin(),pivot.end(),0);
                std::fill(kernel_basis.begin(),kernel_basis.end(),0);
                int dim=0;
                U origin=xs[first];
                for(size_t j=first+1;j<std::min(xs.size(),first+n+1);j++){
                    U v=xs[j]^origin,y=M(v);
                    while(y){
                        int i=top(y);
                        if(!pivot[i]){pivot[i]=y;payload[i]=v;break;}
                        y^=pivot[i];v^=payload[i];
                    }
                    while(!y && v){
                        int i=top(v);
                        if(!kernel_basis[i]){
                            kernel_basis[i]=v;
                            kernel[dim++]=v;
                            break;
                        }
                        v^=kernel_basis[i];
                    }
                }
                U y=M(origin)^target,x=origin;
                while(y && pivot[top(y)]){
                    int i=top(y);
                    x^=payload[i];y^=pivot[i];
                }
                if(y)continue;
                for(U i=0;i<(U(1)<<dim);i++){
                    if(i)x^=kernel[std::countr_zero(i)];
                    ++candidates;
                    U w=(x*inv2)&modmask;
                    U v=(unshift(w,b)*inv1)&modmask;
                    if((v&mask(p))!=lo)continue;
                    U u=unshift(v,a),vh=raw((u+stride)&modmask);
                    if((vh&mask(q))==key && out(vh)==(x>>n))found.push_back(u);
                }
            }
            xs.clear();
        }
        keys.clear();
    }
    std::sort(found.begin(),found.end());
    found.erase(std::unique(found.begin(),found.end()),found.end());
    if(found!=expected)std::abort();
    std::cout<<n<<','<<(singular?"singular":"regular")<<','<<flats<<','<<candidates<<','<<found.size()<<'\n';
    return 0;
}
