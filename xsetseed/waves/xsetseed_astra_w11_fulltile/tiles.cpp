// Exact deterministic physical join, with a disjoint-interval oracle for the relaxed box.
#include "../xsetseed_astra_w2_invgraph/common.hpp"
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>

struct Mixer {
    Model word;
    U I, J, G, W, K, L;
    Mixer(int n, U i, U j, U g) : word(n), I(i), J(j), G(g), W(2*mask(n-word.a)), K(inv(i)), L(inv(j)) {}
    U v(U x) const { return word.unshift(J*x & word.m, word.b)*I & word.m; }
    U seed(U x) const { return word.unshift(v(x), word.a); }
    U mix(U u) const {
        u &= word.m;
        U y = K*(u^(u>>word.a)) & word.m;
        return L*(y^(y>>word.b)) & word.m;
    }
    bool accepts(U l, U h) const {
        U d = v(h)-v(l)-G;
        return std::min(d & word.m, -d & word.m) <= W;
    }
};

struct Axis { U q, rad; int shift; };
struct Envelope {
    const Mixer& m;
    int d, s1, s2, r, h;
    U mod, clear;
    std::vector<Axis> axes;
    std::vector<std::pair<U,U>> intervals;
    std::vector<unsigned> first_interval;
    int cell_shift=0;

    Envelope(const Mixer& model, int residual) : m(model), d(m.word.n-residual),
        s1(d-m.word.b), s2(std::max(0,d-2*m.word.b)), r(residual),
        h(std::min(r,m.word.n-2*m.word.b)), mod(mask(d)),
        clear(mod & ~(mask(r)<<s1) & ~(mask(h)<<s2)) {
        int num; std::cin >> num;
        for (int j=0; j<num; ++j) {
            U q,rad; std::cin >> q >> rad;
            if (2*rad < mod) axes.push_back({q, rad, int(std::bit_width(rad))});
        }
        std::vector<std::pair<U,U>> raw;
        for (int x=-int(mask(r)); x<=int(mask(r)); ++x)
            for (int y=-int(mask(h)); y<=int(mask(h)); ++y) {
                U z=m.I*((U(x)<<s1)+(U(y)<<s2));
                U lo=(z-m.W)&mod, hi=(z+m.W)&mod;
                if (lo<=hi) raw.emplace_back(lo, hi);
                else { raw.emplace_back(0,hi); raw.emplace_back(lo,mod); }
            }
        if (2*m.W>=mod) {intervals.emplace_back(0,mod); first_interval={0}; cell_shift=d; return;}
        std::sort(raw.begin(),raw.end());
        for (auto [lo,hi]:raw) {
            if (intervals.empty() || lo>intervals.back().second+1) intervals.emplace_back(lo,hi);
            else intervals.back().second=std::max(intervals.back().second,hi);
        }
        cell_shift=std::max(int(std::bit_width(2*m.W+1))-1,d-23);
        first_interval.resize((mod>>cell_shift)+1);
        unsigned pos=0;
        for (U i=0;i<first_interval.size();++i) {
            while(pos<intervals.size() && intervals[pos].second<(i<<cell_shift)) ++pos;
            first_interval[i]=pos;
        }
    }
    U phase(U x, int side) const {
        return (m.I*(m.word.unshift(x*m.J & mod,m.word.b)&clear)-side*m.G)&mod;
    }
    bool contains(U delta) const {
        unsigned j=first_interval[delta>>cell_shift];
        while (j<intervals.size() && intervals[j].second<delta) ++j;
        return j<intervals.size() && intervals[j].first<=delta;
    }
};

struct Label { U raw, send; };
using Sides=std::array<std::vector<Label>,2>;
struct Counts { U records=0, blocks=0, bitwords=0, axis_candidates=0, box=0, det=0, seeds=0, matching=0; };
using Edge=std::pair<int,int>;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();}

// Up to 64 right labels per machine word. Coarsen bins to avoid empty dense tables.
struct Bins {
    Axis axis;
    U last;
    std::vector<U> members;
    Bins(const Axis& a, const Envelope& env, int population) : axis(a) {
        int bits=std::bit_width(unsigned(population));
        axis.shift=std::max(axis.shift,env.d-bits);
        last=env.mod>>axis.shift;
        members.resize(last+1);
    }
    U lookup(U center, const Envelope& env) const {
        U first=((center-axis.rad)&env.mod)>>axis.shift;
        U lastbin=((center+axis.rad)&env.mod)>>axis.shift;
        U out=members[first] | members[lastbin];
        if (((first+1)&last)!=lastbin && first!=lastbin) out |= members[(first+1)&last];
        // The range can wrap into its starting bin only if there are at most two bins.
        if (first==lastbin && ((center-axis.rad)&env.mod)>((center+axis.rad)&env.mod))
            out |= members[(first+1)&last];
        return out;
    }
};

struct Entry { int id; U value; };
void join(const Mixer& m,const Envelope& env,const Sides& lists,int k,int f,Counts& count,
          std::vector<U>& seeds,std::vector<Edge>* answers=nullptr,bool measure_matching=false) {
    const int groups=1<<f, low=m.word.n-k;
    std::array<std::vector<std::vector<int>>,2> by;
    for (int s:{0,1}) {
        by[s].resize(groups);
        for (int j=0; j<int(lists[s].size()); ++j) by[s][lists[s][j].send&mask(f)].push_back(j);
    }
    for (int gl=0;gl<groups;++gl) if (!by[0][gl].empty())
        for (int gr=0;gr<groups;++gr) if (!by[1][gr].empty()) {
            ++count.blocks;
            std::vector<Entry> rows,cols;
            auto prepare=[&](int side,int own,int opp,std::vector<Entry>& out) {
                out.reserve(by[side][own].size());
                for (int id:by[side][own])
                    out.push_back({id,env.phase(lists[side][id].raw^(U(opp)<<low),side)});
                count.records+=out.size();
            };
            prepare(0,gl,gr,rows); prepare(1,gr,gl,cols);
            U previous_box=count.box;
            std::vector<bool> used_row(measure_matching?rows.size():0),used_col(measure_matching?cols.size():0);
            for (int start=0;start<int(cols.size());start+=64) {
                int ncol=std::min(64,int(cols.size())-start);
                std::vector<Bins> bins;
                for (auto a:env.axes) {
                    bins.emplace_back(a,env,ncol);
                    auto& table=bins.back();
                    for (int j=0;j<ncol;++j) {
                        U bin=((a.q*cols[start+j].value)&env.mod)>>table.axis.shift;
                        table.members[bin] |= 1ull<<j;
                    }
                }
                for (int row=0;row<int(rows.size());++row) {
                    auto [i,left]=rows[row];
                    U eligible=mask(ncol);
                    for (const auto& table:bins) {
                        ++count.bitwords;
                        eligible &= table.lookup(table.axis.q*left&env.mod,env);
                        if (!eligible) break;
                    }
                    while (eligible) {
                        int col=start+std::countr_zero(eligible); eligible &= eligible-1;
                        auto [j,right]=cols[col];
                        ++count.axis_candidates;
                        if (!env.contains((left-right)&env.mod)) continue;
                        ++count.box;
                        if (measure_matching && !used_row[row] && !used_col[col]) {
                            used_row[row]=used_col[col]=true; ++count.matching;
                        }
                        U x=lists[0][i].raw^(lists[1][j].send<<low);
                        U y=lists[1][j].raw^(lists[0][i].send<<low);
                        if (!m.accepts(x,y)) continue;
                        ++count.det;
                        if (answers) answers->emplace_back(i,j);
                        U u=m.seed(x);
                        if (m.mix(u+m.G)==y) {++count.seeds; seeds.push_back(u);}
                    }
                }
            }
            if (measure_matching && gl==gr && (gl==0 || gl==groups-1)) {
                U direct_count=0;
                for (auto a:rows) for (auto b:cols) direct_count+=env.contains((a.value-b.value)&env.mod);
                if (count.box-previous_box!=direct_count) throw std::runtime_error("axis grid missed box pairs");
                int i=rows.front().id,j=cols.back().id;
                U x=lists[0][i].raw^(lists[1][j].send<<low), y=lists[1][j].raw^(lists[0][i].send<<low);
                auto whole_clear=[&](U x) {
                    U top=mask(env.r)<<env.d, variable=0;
                    for (int bit=0;bit<m.word.n;bit+=m.word.b) variable |= top>>bit;
                    return m.word.unshift(x*m.J&m.word.m,m.word.b)&~variable;
                };
                U base=m.I*(whole_clear(y)-whole_clear(x))-m.G;
                bool found=false;
                for(int a=-int(mask(env.r));a<=int(mask(env.r));++a)
                    for(int b=-int(mask(env.h));b<=int(mask(env.h));++b) {
                        U z=base+m.I*((U(a)<<env.s1)+(U(b)<<env.s2));
                        found |= std::min(z&env.mod,-z&env.mod)<=m.W;
                    }
                if (found!=env.contains((rows.front().value-cols.back().value)&env.mod))
                    throw std::runtime_error("independent signed-box check differs");
            }
        }
}

void report(const Counts& c) {
    std::cout<<",\"blocks\":"<<c.blocks<<",\"records\":"<<c.records<<",\"axis_word_queries\":"<<c.bitwords
      <<",\"bin_candidates\":"<<c.axis_candidates<<",\"box_pairs\":"<<c.box<<",\"deterministic\":"<<c.det
      <<",\"seeds\":"<<c.seeds<<",\"greedy_matching\":"<<c.matching;
}

U reverse_bits(U x,int n) {
    U out=0;
    for(int i=0;i<n;++i) {out=(out<<1)|(x&1); x>>=1;}
    return out;
}

std::vector<Edge> literal(const Mixer& m,const Sides& lists,int k) {
    std::vector<Edge> edges;
    int d=m.word.n-k;
    for(int i=0;i<int(lists[0].size());++i) for(int j=0;j<int(lists[1].size());++j) {
        U x=lists[0][i].raw^(lists[1][j].send<<d), y=lists[1][j].raw^(lists[0][i].send<<d);
        auto unmix=[&](U w) {
            U prod=w*m.J&m.word.m, z=prod;
            for(int b=m.word.b;b<m.word.n;b+=m.word.b) z^=prod>>b;
            return z*m.I&m.word.m;
        };
        U delta=unmix(y)-unmix(x)-m.G;
        if ((delta&m.word.m)<=m.W || (-delta&m.word.m)<=m.W) edges.emplace_back(i,j);
    }
    return edges;
}

int main(int argc,char** argv) {
    int n,k,f; U I,J,stride;
    if (argc!=2 || !(std::cin>>n>>k>>f>>I>>J>>stride)) return 2;
    Mixer m(n,I,J,stride); auto setup=Clock::now(); Envelope env(m,k-f); double setup_seconds=elapsed(setup);
    if (!std::cin) throw std::runtime_error("incomplete envelope");
    std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"f\":"<<f<<",\"intervals\":"<<env.intervals.size()<<",\"setup_seconds\":"<<setup_seconds;
    Sides lists;
    Counts stats;
    std::vector<U> seeds;
    if (std::string(argv[1])=="native") {
        for(int side:{0,1}) {
            int len; std::cin>>len;
            while(len--) {Label a; std::cin>>a.raw>>a.send; lists[side].push_back(a);}
        }
        if (!std::cin) throw std::runtime_error("incomplete labels");
        auto begin=Clock::now(); std::vector<Edge> found;
        join(m,env,lists,k,f,stats,seeds,&found,true);
        double seconds=elapsed(begin); begin=Clock::now();
        std::sort(found.begin(),found.end());
        if (found!=literal(m,lists,k)) throw std::runtime_error("native interval pairs differ");
        std::cout<<",\"report_seconds\":"<<seconds<<",\"oracle_seconds\":"<<elapsed(begin)
                 <<",\"oracle_pairs\":"<<U(lists[0].size())*lists[1].size();
    } else {
        if (n<12 || n>24) return 2;
        U mh=m.word.m,ml=mh;
        if (n%2) {mh^=2; ml^=4;}
        int half=(n+1)/2;
        std::vector<U> rev(1u<<half);
        for(U i=0;i<rev.size();++i) rev[i]=reverse_bits(i,half);
        auto obs=[&](U x,U y){
            U v=((rev[x&mask(half)]<<half)|rev[x>>half])>>(2*half-n);
            return (y&mh)^(v&ml);
        };
        U rng=38973621+n, target=randword(rng)&m.word.m;
        if(n%3==0) {U u=randword(rng)&m.word.m; target=obs(m.mix(u),m.mix(u+stride));}
        Basis kernel{};
        for (int j=0;j<n;++j) kernel[j]={(ml>>j&1)<<j,(mh>>j&1)<<(n-1-j)};
        Split chart(n,k,kernel); Pair root{target&mh,reverse_bits(target&~mh,n)};
        int len=1<<(k-chart.shared), d=n-k;
        for(auto& list:lists) list.resize(len);
        std::vector<Pair> left(len),right(len);
        for(int i=0;i<len;++i) {
            left[i]=at(chart.axes,U(i)<<chart.shared); right[i]=at(chart.axes,U(i)<<k);
        }
        U tiles=1ull<<(n-chart.inner);
        for(U outer=0;outer<tiles;++outer) for(int s=0;s<(1<<chart.shared);++s) {
            Pair base=root^at(chart.axes,outer<<chart.inner)^at(chart.axes,s);
            for(int i=0;i<len;++i) {
                lists[0][i]={base.l^left[i].l,left[i].h>>d};
                lists[1][i]={base.h^right[i].h,right[i].l>>d};
            }
            bool audit=(outer==0);
            std::vector<Edge> found;
            join(m,env,lists,k,f,stats,seeds,audit?&found:nullptr);
            if (audit) {
                std::sort(found.begin(),found.end());
                if(found!=literal(m,lists,k)) throw std::runtime_error("small interval pairs differ");
            }
        }
        std::vector<U> truth;
        for(U u=0;u<=m.word.m;++u) if(obs(m.mix(u),m.mix(u+stride))==target) truth.push_back(u);
        std::sort(seeds.begin(),seeds.end());
        if(seeds!=truth) throw std::runtime_error("full seed set differs");
        std::cout<<",\"tiles\":"<<tiles<<",\"shared\":"<<chart.shared<<",\"forward_checked\":"<<(1ull<<n);
    }
    report(stats); std::cout<<"}\n";
}
