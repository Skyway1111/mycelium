// Graph-dependent private flags for inverse phases that are binary linear.
struct RawBasis {
    std::array<D,128> piv{};
    bool add(D x) {
        while(x) {
            int i=U(x>>64)?63+std::bit_width(U(x>>64)):std::bit_width(U(x))-1;
            if(!piv[i]) {piv[i]=x; return true;}
            x^=piv[i];
        }
        return false;
    }
};
static Words interval_masks(int bits,bool half) {
    U m=mask(bits),translation=half?(U(1)<<(bits-1)):0;
    Words out{translation};
    for(int j=1;j<=bits;j++) {
        out.push_back(mask(j)^translation);
        if(j<bits) out.push_back((mask(j)<<1)^translation);
    }
    std::sort(out.begin(),out.end());
    out.erase(std::unique(out.begin(),out.end()),out.end());
    for(U x:out) if(x&~m) throw std::runtime_error("mask width");
    return out;
}
static void aligned(const Instance& f,bool audit) {
    int k,whole; Pair base;
    std::cin>>k>>whole>>base[0]>>base[1];
    const int r=f.a/4,ell=f.a-1,outerbits=k-r;
    const U top=U(1)<<(f.n-1);
    if(k<r||k>2*r||r<1||k>14||(f.k1!=1&&f.k1!=(1|top))||(f.k2!=1&&f.k2!=(1|top)) ||
       (f.g&~top)>mask(f.n-ell)) throw std::runtime_error("unsupported affine tile");
    if(f.syndrome(base[0],base[1])!=f.target) throw std::runtime_error("invalid origin");
    auto diff=[&](D raw){
        auto z=unpack(raw); return f.phase(z[0])^f.phase(z[1]);
    };
    RawBasis span; std::array<std::vector<D>,2> words;
    for(auto& side:words) {
        Elim quotient; std::vector<D> input;
        for(int i=0;i<k;i++) {
            Pair z;std::cin>>z[0]>>z[1];D v=pack(z);
            if(!span.add(v)||f.syndrome(z[0],z[1])) throw std::runtime_error("nonprivate basis");
            input.push_back(v);
            quotient.add(outerbits?diff(v)>>(f.n-outerbits):0,v);
        }
        if(int(quotient.kernel.size())<r) throw std::runtime_error("short canonical flag");
        std::vector<D> basis(quotient.kernel.begin(),quotient.kernel.begin()+r);
        RawBasis local;for(D v:basis) local.add(v);
        for(D v:input) if(local.add(v)) basis.push_back(v);
        affine(basis,0,[&](D v){side.push_back(v);});
    }
    std::vector<D> outer;
    for(D v:f.all.kernel) if(span.add(v)) outer.push_back(v);
    if(int(outer.size())!=f.n-2*k) throw std::runtime_error("outer dimension");
    if(!whole) outer.clear();
    std::array<Words,2> keys;
    for(int s=0;s<2;s++) for(D x:words[s]) keys[s].push_back(diff(x)>>(f.n-ell));
    auto fine_masks=interval_masks(ell,f.g&top),coarse_masks=interval_masks(r,f.g&top);
    std::vector<bool> coarse_allowed(U(1)<<outerbits);
    for(U x:coarse_masks) coarse_allowed[x>>(r-outerbits)]=true;
    U R=U(1)<<r,N=U(1)<<k,tiles=0,blocks=0,live=0,tags=0,lookups=0,proposed=0,interval=0,pairs=0;
    Words all_seeds;
    affine(outer,pack(base),[&](D origin){
        ++tiles; U shift=diff(origin)>>(f.n-ell);
        std::vector<D> det,want_det; Words got,want;
        for(U p=0;p<N;p+=R) for(U q=0;q<N;q+=R) {
            ++blocks;
            if(!coarse_allowed[(shift^keys[0][p]^keys[1][q])>>(ell-outerbits)]) continue;
            ++live;
            for(U i0=p;i0<p+R;i0+=R/2) for(U j0=q;j0<q+R;j0+=R/2) {
                std::vector<std::pair<U,U>> index;
                for(U j=j0;j<j0+R/2;j++) index.push_back({keys[1][j],j});
                std::sort(index.begin(),index.end()); tags+=R;
                for(U i=i0;i<i0+R/2;i++) for(U m:fine_masks){
                    ++lookups; U find=m^shift^keys[0][i];
                    auto it=std::lower_bound(index.begin(),index.end(),std::pair<U,U>{find,0});
                    for(;it!=index.end()&&it->first==find;++it) {
                        ++proposed;D raw=origin^words[0][i]^words[1][it->second];
                        auto [l,h]=unpack(raw);U phase=f.phase(l);
                        if(!f.close(phase,f.phase(h))) continue;
                        if(audit) det.push_back(raw);
                        U u=unshift(phase,f.a);
                        if(f.f(u+f.g)==h) {
                            if(audit) got.push_back(u); else std::cout<<u<<'\n';
                        }
                    }
                }
            }
        }
        if(!audit) return;
        for(D p:words[0]) for(D q:words[1]) {
            ++pairs;D raw=origin^p^q;auto [l,h]=unpack(raw);U phase=f.phase(h);
            if(f.close(f.phase(l),phase)) want_det.push_back(raw);
            U u=(unshift(phase,f.a)-f.g)&f.w;
            if(f.f(u)==l) want.push_back(u);
        }
        std::sort(det.begin(),det.end());std::sort(want_det.begin(),want_det.end());
        std::sort(got.begin(),got.end());std::sort(want.begin(),want.end());
        if(det!=want_det||got!=want) throw std::runtime_error("aligned tile oracle");
        interval+=det.size();all_seeds.insert(all_seeds.end(),got.begin(),got.end());
    });
    if(!audit) return;
    Count check(true);check.seeds=all_seeds;
    if(whole) forward_oracle(f,check,f.w,0);
    std::cout<<"{\"tiles\":"<<tiles<<",\"blocks\":"<<blocks<<",\"live\":"<<live<<",\"tags\":"<<tags
             <<",\"lookups\":"<<lookups<<",\"proposed\":"<<proposed<<",\"interval\":"<<interval
             <<",\"pairs\":"<<pairs<<",\"oracle\":"<<check.oracle<<",\"seeds\":"<<all_seeds.size()<<"}\n";
}
