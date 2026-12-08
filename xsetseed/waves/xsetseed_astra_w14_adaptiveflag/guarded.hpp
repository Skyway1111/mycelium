// Coordinate along a union of integer arcs, measured by its number of residues.
struct UnionCells {
    struct Arc {U lo,hi,offset;};
    U mod,radius,chunk,total=0;
    std::vector<Arc> arcs;
    template<class Visit> void ranges(U center,D pad,Visit visit) const {
        if (pad>=mod/2) {visit(0,mod-1);return;}
        U lo=(center-U(pad))&(mod-1),hi=(center+U(pad))&(mod-1);
        if (lo<=hi) visit(lo,hi); else {visit(0,hi);visit(lo,mod-1);}
    }
    UnionCells(U m,D err,U colors,const Words& centers):mod(m),radius(U(std::min(err,D(m/2)))) {
        std::vector<std::pair<U,U>> intervals;
        for (U x:centers) ranges(x,radius,[&](U lo,U hi){intervals.emplace_back(lo,hi);});
        std::sort(intervals.begin(),intervals.end());
        for (auto [lo,hi]:intervals) {
            if (arcs.empty() || lo>arcs.back().hi+1) arcs.push_back({lo,hi,0});
            else arcs.back().hi=std::max(hi,arcs.back().hi);
        }
        for (auto& a:arcs) {a.offset=total;total+=a.hi-a.lo+1;}
        chunk=std::max(std::min(mod,2*radius+1),1+(total-1)/(colors-1));
    }
    U prefix(U x) const {
        auto it=std::lower_bound(arcs.begin(),arcs.end(),x,[](Arc a,U pos){return a.lo<pos;});
        if (it==arcs.begin()) return 0;
        --it; return it->offset+std::min(x-it->lo,it->hi-it->lo+1);
    }
    U cell(U x) const {U p=prefix(x);return prefix(x+1)==p?~U(0):p/chunk;}
    Words possible(U x) const {
        Words out;
        ranges(x,radius,[&](U lo,U hi){
            U from=prefix(lo),end=prefix(hi+1);
            if (from!=end) for (U c=from/chunk;c<=(end-1)/chunk;c++) out.push_back(c);
        });
        std::sort(out.begin(),out.end());out.erase(std::unique(out.begin(),out.end()),out.end());
        return out;
    }
};
static void guarded(const Instance& f,bool audit) {
    int k,whole,e,cell_bits;std::int64_t q,c; Pair given{};
    std::cin>>k>>whole>>e>>cell_bits>>q>>c>>given[0]>>given[1];
    int r=f.a/4;
    if (r<1 || k<r || k>2*r || k>16 || cell_bits<1 || cell_bits>k+1 || e<1 || e>f.n-k || !(q&c&1) ||
        ((U(q)*f.I-U(c))&mask(e)) || ((given[0]|given[1])&~f.w) || f.syndrome(given[0],given[1])!=f.target)
        throw std::runtime_error("invalid union chart");
    U modulus=U(1)<<e,N=U(1)<<k,B=U(1)<<cell_bits;
    D err=D(magnitude(c))*mask(f.n-f.b),fine=2*err+D(magnitude(q))*f.W;
    auto directions=get_private(f,k);
    std::array<Flat,2> side; Flat all;
    for (int s=0;s<2;s++) {
        affine(directions[s],0,[&](D v){side[s].push_back(v);});
        all.insert(all.end(),directions[s].begin(),directions[s].end());
    }
    Flat outer=complement(all,f.all.kernel);
    if (!whole) outer.clear();
    U tiles=0,cell_tags=0,coarse_visits=0,proposals=0,interval=0,same=0,pairs=0,components=0;
    Count seeds(audit);
    affine(outer,pack(given),[&](D origin){
        ++tiles; Words l(N),h(N);
        for (U i=0;i<N;i++) {
            l[i]=(U(c)*f.J*unpack(origin^side[0][i])[0])&(modulus-1);
            h[i]=(U(c)*f.J*unpack(origin^side[1][i])[1]-U(q)*f.g)&(modulus-1);
        }
        UnionCells cells(modulus,err,B,l);components+=cells.arcs.size();
        std::vector<Words> colors(1+(cells.total-1)/cells.chunk);
        std::vector<std::pair<U,U>> sorted;
        for (U j=0;j<N;j++) {
            sorted.emplace_back(h[j],j);
            for (U color:cells.possible(h[j])) {colors[color].push_back(j);++cell_tags;}
        }
        std::sort(sorted.begin(),sorted.end());
        std::vector<int> seen(N,-1),covered(N,-1);std::vector<D> got,reference;
        Words want;
        for (U i=0;i<N;i++) {
            auto submit=[&](U j) {
                if (seen[j]==int(i)) return;
                seen[j]=int(i);++proposals;
                D raw=origin^side[0][i]^side[1][j];auto [x,y]=unpack(raw);
                U v=f.phase(x);if (!f.close(v,f.phase(y))) return;
                ++interval;if (audit) got.push_back(raw);
                U u=unshift(v,f.a);if (f.f(u+f.g)==y) seeds.emit(u);
            };
            for (U color:cells.possible(l[i])) {
                ++cell_tags;
                for (U j:colors[color]) {covered[j]=int(i);++coarse_visits;submit(j);}
            }
            cells.ranges(l[i],fine,[&](U lo,U hi){
                auto it=std::lower_bound(sorted.begin(),sorted.end(),std::pair{lo,U(0)});
                for (;it!=sorted.end() && it->first<=hi;++it) submit(it->second);
            });
            if (audit) for (U j=0;j<N;j++) {
                ++pairs;D raw=origin^side[0][i]^side[1][j];auto [x,y]=unpack(raw);
                U vl=f.phase(x),vh=f.phase(y);
                U a=cells.cell(U(q)*vl&(modulus-1)),b=cells.cell(U(q)*(vh-f.g)&(modulus-1));
                if (a==~U(0)) throw std::runtime_error("outside left support");
                if (a==b) {++same;if (covered[j]!=int(i)) throw std::runtime_error("missed common cell");}
                if (f.close(vl,vh)) reference.push_back(raw);
                U u=(unshift(vh,f.a)-f.g)&f.w;if (f.f(u)==x) want.push_back(u);
            }
        }
        if (audit) {
            std::sort(got.begin(),got.end());std::sort(reference.begin(),reference.end());
            if (got!=reference) throw std::runtime_error("union interval sets");
            if (!whole) seeds.check(std::move(want));
        }
    });
    if (!audit) return;
    if (whole) forward_oracle(f,seeds,f.w,0);
    std::cout<<"{\"tiles\":"<<tiles<<",\"components\":"<<components<<",\"tags\":"<<cell_tags
             <<",\"coarse_visits\":"<<coarse_visits<<",\"proposals\":"<<proposals<<",\"same\":"<<same
             <<",\"interval\":"<<interval<<",\"pairs\":"<<pairs<<",\"oracle\":"<<seeds.oracle
             <<",\"seeds\":"<<seeds.seeds.size()<<"}\n";
}
