// Linear matching keys on Cartesian products, with witnesses for the full word.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <map>
#include <random>
#include <string>
#include <vector>
using U=uint64_t;
using namespace std;
constexpr U K1=0xbf58476d1ce4e5b9ULL,K2=0x94d049bb133111ebULL,G=0x9e3779b97f4a7c15ULL;
U mask(int n){return n==64?~U(0):(U(1)<<n)-1;}
U inv(U odd){U u=1; for(int i=0;i<6;i++)u*=2-odd*u;return u;}
U shift(U u,int s){return u^(u>>s);}
U unshift(U u,int s){for(int j=s;j<64;j*=2)u^=u>>j;return u;}
struct Span{
    array<U,64> p{};int rank=0;
    bool add(U x){
        while(x){int k=bit_width(x)-1;if(!p[k]){p[k]=x;rank++;return true;}x^=p[k];}
        return false;
    }
};
struct Model{
    int n,a,b;U m,origin,delta;
    array<array<U,256>,8> tab{};
    vector<U> cols;
    Model(int bits):n(bits),a((30*n+32)/64),b((27*n+32)/64),m(mask(n)){
        mt19937_64 rng(158209+n);
        Span span;
        while(span.rank<n){U c=rng()&m;if(span.add(c))cols.push_back(c);}
        for(int j=0;j<n;j++)for(int v=0;v<256;v++)if(v>>(j%8)&1)tab[j/8][v]^=cols[j];
        origin=rng()&m;
        delta=offset(origin);
    }
    U mat(U x) const{U y=0;for(int j=0;j<(n+7)/8;j++)y^=tab[j][(x>>(8*j))&255];return y;}
    U first(U u)const{return (K1*shift(u&m,a))&m;}
    U second(U y)const{return (K2*shift(y&m,b))&m;}
    U offset(U u)const{return (first(u+G)-first(u))&m;}
    pair<U,U> branches(U z,int mode)const{
        if(mode==5 || mode==6){U y=mode==5?z:unshift(z,b);return {second(y),mat(second(y+delta))};}
        if(mode>=4)z=z*inv(K2)&m;
        if(mode>=3)z=unshift(z,b);
        if(mode>=2)z=z*inv(K1)&m;
        if(mode>=1)z=unshift(z,a);
        return {second(first(z)),mat(second(first(z+G)))};
    }
    vector<U> fiber(U u,bool fine)const{
        U eta=((u+G)&m)^u,fix=eta&(m>>1),beta=shift(eta,a)&(m>>1);
        array<U,64> piv{},pre{};
        vector<U> dirs;
        for(int j=0;j<n;j++)if(!(fix>>j&1)){
            U v=U(1)<<j,x=fine?(shift(v,a)&beta):0;
            while(x){int i=bit_width(x)-1;
                if(!piv[i]){piv[i]=x;pre[i]=v;break;}
                x^=piv[i];v^=pre[i];
            }
            if(!x)dirs.push_back(v);
        }
        return dirs;
    }
};
struct Cube{
    U base;vector<U> dirs;array<array<U,256>,8> tab{};
    Cube(U u,const vector<U>& v):base(u),dirs(v){
        for(size_t j=0;j<v.size();j++)for(int i=0;i<256;i++)if(i>>(j%8)&1)tab[j/8][i]^=v[j];
    }
    U get(U x)const{
        U z=base;for(size_t i=0;i<(dirs.size()+7)/8;i++)z^=tab[i][(x>>(8*i))&255];return z;
    }
};
U syndrome(pair<U,U> v){return v.first^v.second;}
U difference(pair<U,U> v){return v.first-v.second;}
const array<string,7> names={"u","v","y","w","x","one_y","one_w"};
vector<U> axes(int lo,int hi){vector<U> v;for(int j=lo;j<hi;j++)v.push_back(U(1)<<j);return v;}
void partition(const Model& m,const Cube& cube,int mode,const string& condition,int trial,int k,int layout){
    int d=cube.dirs.size();if(d<k)return;
    vector<int> order(d);iota(order.begin(),order.end(),0);
    mt19937_64 rng(341111+d+17*k+143*trial+311*layout+547*mode);
    if(layout==2)shuffle(order.begin(),order.end(),rng);
    vector<U> chunks(k);
    for(int i=0;i<d;i++)chunks[layout==1?i%k:i*k/d]|=U(1)<<order[i];
    Span mixed,forbidden,variation;
    auto value=[&](U x){return m.branches(cube.get(x),mode);};
    auto anchor=value(0);
    int modbits=m.n;
    auto consume=[&](U z){
        auto v=value(z);
        U h=syndrome(v)^syndrome(anchor),add=difference(v)-difference(anchor);
        variation.add(h);
        for(int i=0;i<k;i++){
            auto local=value(z&chunks[i]);
            h^=syndrome(local)^syndrome(anchor);
            add-=difference(local)-difference(anchor);
            if(k==2){
                if(i==0)forbidden.add(v.first^local.first);
                else forbidden.add(v.second^local.second);
            }
        }
        mixed.add(h);
        modbits=min(modbits,countr_zero(add));
    };
    auto finished=[&](){return mixed.rank==m.n && (!modbits) && (k!=2 || forbidden.rank==m.n);};
    for(int i=0;i<768 && !finished();i++)consume(rng()&mask(d));
    bool exhaustive=false;
    if(!finished() && d<=24){
        U stop=U(1)<<d;
        for(U z=0;z<stop;z++) {consume(z);if(finished())break;}
        exhaustive=true;
    }
    auto active=[&](Span span){int rank=span.rank;for(U x:variation.p)span.add(x);return span.rank-rank;};
    cout<<"{\"n\":"<<m.n<<",\"mode\":\""<<names[mode]<<"\",\"condition\":\""<<condition
        <<"\",\"trial\":"<<trial<<",\"geometry\":"<<layout<<",\"lists\":"<<k
        <<",\"free\":"<<d<<",\"base\":"<<cube.base<<",\"xor_dim\":"<<m.n-mixed.rank
        <<",\"strict_dim\":"<<(k==2?m.n-forbidden.rank:-1)<<",\"mod_bits\":"<<modbits
        <<",\"active_xor\":"<<active(mixed)<<",\"exact\":"<<(exhaustive||finished()?"true":"false")<<"}\n";
}
void products(const Model& m){
    mt19937_64 rng(265937+m.n);
    for(int mode=0;mode<7;mode++){
        auto run=[&](U u,vector<U> dirs,string name,int trial){
            Cube cube(u,dirs);
            for(int k=2;k<=4;k++)for(int l=0;l<3;l++) partition(m,cube,mode,name,trial,k,l);
        };
        run(0,axes(0,m.n),"whole",0);
        for(int trial=0;trial<3;trial++){
            U u=rng()&m.m;
            int f=min(18,2*m.n/3);
            run(u,axes(0,f),"upper_limb",trial);
            run(u,axes(m.n-f,m.n),"lower_limb",trial);
            if(mode==0){
                for(bool fine:{false,true}){
                    auto dirs=m.fiber(u,fine);
                    if(fine)for(U v:dirs)assert(m.offset(u^v)==m.offset(u));
                    run(u,dirs,fine?"carry_signed":"carry",trial);
                }
            }
        }
    }
}
void neutral(const Model& m){
    mt19937_64 rng(436625);
    for(int mode=0;mode<7;mode++)for(int trial=0;trial<8;trial++)for(int d:{21,24,30,32,40,48}){
        U base=rng();auto dirs=axes(0,64);
        if(trial%3==1)reverse(dirs.begin(),dirs.end());
        if(trial%3==2)shuffle(dirs.begin(),dirs.end(),rng);
        dirs.resize(d);
        Cube cube(base,dirs);
        for(int k=2;k<=4;k++)for(int layout=0;layout<3;layout++)
            partition(m,cube,mode,"neutral",trial,k,layout);
    }
}
void edges(const Model& m){
    mt19937_64 rng(282529+m.n);
    for(int mode=0;mode<7;mode++){
        vector<U> blocked(m.n);
        vector<Span> sensitiveL(m.n),sensitiveR(m.n);
        vector<Span> cross(m.n*m.n);
        for(int t=0;t<320;t++){
            U z=rng()&m.m;auto v=m.branches(z,mode);
            vector<U> first(m.n);
            for(int i=0;i<m.n;i++){
                auto w=m.branches(z^(U(1)<<i),mode);
                sensitiveL[i].add(v.first^w.first);sensitiveR[i].add(v.second^w.second);
                first[i]=syndrome(w);
            }
            for(int i=0;i<m.n;i++)for(int j=0;j<i;j++){
                auto& s=cross[i*m.n+j];if(s.rank==m.n)continue;
                auto w=m.branches(z^(U(1)<<i)^(U(1)<<j),mode);
                s.add(syndrome(v)^first[i]^first[j]^syndrome(w));
            }
        }
        cout<<"{\"n\":"<<m.n<<",\"mode\":\""<<names[mode]<<"\",\"cross_edges\":[";
        for(int i=0;i<m.n;i++)for(int j=0;j<i;j++)if(cross[i*m.n+j].rank==m.n){
            blocked[i]|=U(1)<<j;blocked[j]|=U(1)<<i;
        }
        for(int i=0;i<m.n;i++)cout<<(i?",":"")<<blocked[i];
        cout<<"],\"strict_edges\":[";
        for(int i=0;i<m.n;i++){
            U word=0;
            for(int j=0;j<m.n;j++)if(j!=i){
                Span s=sensitiveL[j];for(U w:sensitiveR[i].p)s.add(w);
                if(s.rank==m.n)word|=U(1)<<j;
            }
            cout<<(i?",":"")<<word;
        }
        cout<<"]}\n";
    }
}
void fibers(const Model& m){
    // Three exact coarse delta classes. Write toy members for the incidence calculation.
    int w=m.n-m.a+2;
    vector<unsigned> freq(size_t(1)<<w);
    const U ik=inv(K1);
    for(U u=0;u<=m.m;u++)freq[(m.offset(u)*ik)&mask(w)]++;
    U modal=max_element(freq.begin(),freq.end())-freq.begin();
    vector<U> ds={modal,(m.delta*ik)&mask(w),(m.offset(0)*ik)&mask(w)};
    sort(ds.begin(),ds.end());ds.erase(unique(ds.begin(),ds.end()),ds.end());
    for(U u=0;u<=m.m;u++){
        U d=(m.offset(u)*ik)&mask(w);
        if(binary_search(ds.begin(),ds.end(),d)){
            auto v=m.branches(u,0);
            cout<<d<<' '<<u<<' '<<v.first<<' '<<v.second<<'\n';
        }
    }
}
void coarse64(const Model& m){
    mt19937_64 rng(0x198375);
    for(int trial=0;trial<12;trial++){
        U u=rng(),delta=m.offset(u);auto dirs=m.fiber(u,true);
        for(int k=2;k<=4;k++)for(int layout=0;layout<2;layout++){
            vector<U> chunk(k);
            for(int j=0;j<64;j++)chunk[layout?j%k:j*k/64]|=U(1)<<j;
            vector<U> usable;
            for(U d:dirs)for(U c:chunk)if(!(d&~c)){usable.push_back(d);break;}
            Cube cube(u,usable);
            auto v0=m.branches(u,0);Span mixed,strict;
            for(int t=0;t<4096;t++){
                U z=cube.get(rng()),v=z^u;
                assert(delta==m.offset(z));
                auto full=m.branches(z,0);U h=syndrome(full)^syndrome(v0);
                for(int j=0;j<k;j++){
                    U sub=u^(v&chunk[j]);
                    assert(delta==m.offset(sub));
                    auto local=m.branches(sub,0);
                    h^=syndrome(local)^syndrome(v0);
                    if(k==2)strict.add(j==0?(local.first^full.first):(local.second^full.second));
                }
                mixed.add(h);
                if(mixed.rank==64 && (k!=2 || strict.rank==64))break;
            }
            cout<<"{\"trial\":"<<trial<<",\"delta\":"<<delta<<",\"layout\":"<<layout
              <<",\"lists\":"<<k<<",\"usable_bits\":"<<usable.size()
              <<",\"xor_upper\":"<<64-mixed.rank<<",\"strict_upper\":"<<(k==2?64-strict.rank:-1)<<"}\n";
        }
    }
}
void lastcarry(const Model& m){
    mt19937_64 rng(949192+m.n);
    U y=rng()&m.m,eta=y^((y+m.delta)&m.m),gamma=shift(eta,m.b);
    auto value=[&](U w){return (K2*w&m.m)^m.mat(K2*(w^gamma)&m.m);};
    for(int lists=2;lists<=4;lists++)for(int p=m.n/2-2;p<=m.n-lists+1;p++){
        vector<U> chunk{mask(p)};
        for(int j=0;j<lists-1;j++){
            int lo=p+j*(m.n-p)/(lists-1),hi=p+(j+1)*(m.n-p)/(lists-1);
            chunk.push_back(mask(hi)^mask(lo));
        }
        Span ceiling,mixed,high_var,low_var;
        for(int j=p+1;j<m.n;j++){ceiling.add(U(1)<<j);ceiling.add(m.cols[j]);}
        for(int t=0;t<4096;t++){
            U w=rng()&m.m;U h=value(w)^value(0);
            for(U c:chunk)h^=value(w&c)^value(0);
            mixed.add(h);
            high_var.add(value(w&~mask(p))^value(0));
            low_var.add(value(w&mask(p))^value(0));
        }
        auto ext=ceiling;
        for(U x:high_var.p)ext.add(x);
        int activeHigh=ext.rank-ceiling.rank;
        ext=ceiling;for(U x:low_var.p)ext.add(x);
        cout<<"{\"n\":"<<m.n<<",\"lists\":"<<lists<<",\"p\":"<<p
          <<",\"gamma\":"<<gamma<<",\"key_lower\":"<<m.n-ceiling.rank
          <<",\"key_upper\":"<<m.n-mixed.rank<<",\"high_active_lower\":"<<activeHigh
          <<",\"low_active_lower\":"<<ext.rank-ceiling.rank<<"}\n";
    }
}
U graphD(const Model& m,U x,U t){
    U xl=m.mat(x)^t;
    return inv(K1)*(unshift(x*inv(K2)&m.m,m.b)-unshift(xl*inv(K2)&m.m,m.b))&m.m;
}
bool pass32(U d){
    U h=(d>>30)&3,l=d&3;
    return !((h==1&&l==3)||(h==2&&l==1));
}
void small_faces(const Model& m){
    mt19937_64 rng(171717+m.n);
    int done=0;
    for(int trial=0;done<16 && trial<100000;trial++){
        U u=rng()&m.m;auto dirs=m.fiber(u,true);if(dirs.size()<4)continue;
        int shared=dirs.size()-4;shuffle(dirs.begin(),dirs.end(),rng);dirs.resize(4);
        Cube cube(u,dirs);array<pair<U,U>,16> v;
        for(int i=0;i<16;i++){assert(m.offset(cube.get(i))==m.offset(u));v[i]=m.branches(cube.get(i),0);}
        for(int k=2;k<=4;k++){
            vector<U> group(k);for(int j=0;j<4;j++)group[k*j/4]|=U(1)<<j;
            Span mixed,strict,total;
            for(int i=0;i<16;i++){
                U h=syndrome(v[0])^syndrome(v[i]);total.add(h);
                for(int j=0;j<k;j++){
                    auto local=v[i&group[j]];h^=syndrome(v[0])^syndrome(local);
                    if(k==2) strict.add(j==0?(local.first^v[i].first):(local.second^v[i].second));
                }
                mixed.add(h);
            }
            cout<<"{\"n\":"<<m.n<<",\"trial\":"<<done<<",\"base\":"<<u
                <<",\"shared_fiber_bits\":"<<shared<<",\"lists\":"<<k<<",\"key\":"<<m.n-mixed.rank
                <<",\"strict\":"<<(k==2?m.n-strict.rank:-1)<<",\"active\":"<<total.rank-mixed.rank
                <<",\"side_active\":[";
            for(int j=0;j<k;j++){
                auto side=mixed;
                for(int i=0;i<16;i++)side.add(syndrome(v[0])^syndrome(v[i&group[j]]));
                cout<<(j?",":"")<<side.rank-mixed.rank;
            }
            cout<<"]}\n";
        }
        done++;
    }
    assert(done==16);
}
void physical_last(const Model& m){
    mt19937_64 rng(2756281+m.n);
    int p=m.n/2+1;
    for(int trial=0;trial<24;trial++){
        U y=rng()&m.m,w=shift(y,m.b),eta=y^((y+m.delta)&m.m);
        U fixed=eta&(m.m>>1),gamma=shift(eta,m.b);
        auto f=[&](U x){return (K2*x&m.m)^m.mat(K2*(x^gamma)&m.m);};
        for(int k=2;k<=4;k++){
            vector<vector<U>> dirs(k);vector<U> blocks(k);
            blocks[0]=mask(p);
            for(int j=0;j<k-1;j++)blocks[j+1]=mask(p+(j+1)*(m.n-p)/(k-1))^mask(p+j*(m.n-p)/(k-1));
            for(int j=0;j<k;j++){
                array<U,64> piv{},pre{};
                for(U b=blocks[j];b;b&=b-1){
                    U v=b&-b,h=unshift(v,m.b)&fixed;
                    while(h){
                        int i=bit_width(h)-1;
                        if(!piv[i]){piv[i]=h;pre[i]=v;break;}
                        h^=piv[i];v^=pre[i];
                    }
                    if(!h)dirs[j].push_back(v);
                }
            }
            vector<U> all,localmask;int pos=0;
            for(auto& d:dirs){
                int size=int(d.size());localmask.push_back(mask(pos+size)^mask(pos));
                all.insert(all.end(),d.begin(),d.end());pos+=size;
            }
            Cube cube(w,all);Span mixed,ceiling;
            for(int j=p+1;j<m.n;j++){ceiling.add(U(1)<<j);ceiling.add(m.cols[j]);}
            vector<Span> sides(k);
            auto consume=[&](U a){
                U z=cube.get(a),raw=unshift(z,m.b);
                assert((raw^((raw+m.delta)&m.m))==eta);
                U h=f(z)^f(w);
                for(int j=0;j<k;j++){
                    U v=f(cube.get(a&localmask[j]))^f(w);
                    h^=v;sides[j].add(v);
                }
                mixed.add(h);
            };
            for(int t=0;t<1024;t++)consume(rng()&mask(pos));
            bool exact=mixed.rank==ceiling.rank;
            if(!exact && pos<=18){
                for(U a=0;a<(U(1)<<pos);a++)consume(a);
                exact=true;
            }
            cout<<"{\"n\":"<<m.n<<",\"trial\":"<<trial<<",\"lists\":"<<k
               <<",\"p\":"<<p<<",\"eta\":"<<eta<<",\"base_y\":"<<y
               <<",\"shared_bits\":"<<m.n-popcount(fixed)-pos<<",\"dimensions\":[";
            for(int j=0;j<k;j++)cout<<(j?",":"")<<dirs[j].size();
            cout<<"],\"key_lower\":"<<(exact?m.n-mixed.rank:m.n-ceiling.rank)
                <<",\"key_upper\":"<<m.n-mixed.rank<<",\"side_active_lower\":[";
            for(int j=0;j<k;j++){
                Span v=exact?mixed:ceiling;int r=v.rank;
                for(U x:sides[j].p)v.add(x);
                cout<<(j?",":"")<<v.rank-r;
            }
            cout<<"]}\n";
        }
    }
}
void fine_census(const Model& m){
    vector<bool> visited(size_t(1)<<m.n);
    map<array<int,5>,U> histogram;
    U mass=0;
    for(U u=0;u<=m.m;u++)if(!visited[u]){
        auto dirs=m.fiber(u,true);Cube cube(u,dirs);
        int d=dirs.size();size_t size=size_t(1)<<d;
        vector<pair<U,U>> v(size);Span variation;
        U off=m.offset(u);
        for(size_t i=0;i<size;i++){
            U x=cube.get(i);assert(!visited[x] && m.offset(x)==off);
            visited[x]=true;v[i]=m.branches(x,0);
            variation.add(syndrome(v[i])^syndrome(v[0]));
        }
        mass+=size;
        for(int k=2;k<=min(d,4);k++){
            array<U,4> groups{};
            for(int i=0;i<d;i++)groups[i*k/d]|=U(1)<<i;
            Span mixed,strict;
            for(size_t i=0;i<size;i++){
                U h=syndrome(v[i])^syndrome(v[0]);
                for(int j=0;j<k;j++){
                    auto local=v[i&groups[j]];
                    h^=syndrome(local)^syndrome(v[0]);
                    if(k==2)strict.add(j==0?(v[i].first^local.first):(v[i].second^local.second));
                }
                mixed.add(h);
                if(mixed.rank==m.n && (k!=2||strict.rank==m.n))break;
            }
            auto total=mixed;for(U v:variation.p)total.add(v);
            int key=m.n-mixed.rank,active=total.rank-mixed.rank,sk=k==2?m.n-strict.rank:-1;
            histogram[{d,k,key,active,sk}]++;
        }
    }
    assert(mass==(U(1)<<m.n));
    for(auto [group,freq]:histogram)
       cout<<"{\"n\":"<<m.n<<",\"free\":"<<group[0]<<",\"lists\":"<<group[1]
          <<",\"key\":"<<group[2]<<",\"active\":"<<group[3]
          <<",\"strict\":"<<group[4]<<",\"fibers\":"<<freq<<"}\n";
}
void graph(const Model& m){
    mt19937_64 rng(543927+m.n);
    U t=rng()&m.m;
    if(m.n==64){
        cout<<"{\"n\":64,\"target\":"<<t<<",\"essential_witnesses\":[";
        for(int i=0;i<m.n;i++){
            U x;int attempts=0;
            do{x=rng();attempts++;assert(attempts<100000);}
            while(pass32(graphD(m,x,t))==pass32(graphD(m,x^(U(1)<<i),t)));
            cout<<(i?",":"")<<x;
        }
        cout<<"]}\n";return;
    }
    int k=m.n-m.a+2;
    vector<bool> support(size_t(1)<<k);
    for(U u=0;u<=m.m;u++)support[(m.offset(u)*inv(K1))&mask(k)]=true;
    U bound=2*mask(m.n-m.a),lo=(G-bound)&m.m,passed=0,probes=0;
    vector<U> hits;
    for(U x=0;x<=m.m;x++){
        U d=graphD(m,x,t);
        if(((d-lo)&m.m)>2*bound)continue;
        probes++;
        if(support[d&mask(k)]){hits.push_back(x);passed++;}
    }
    cout<<"{\"n\":"<<m.n<<",\"target\":"<<t<<",\"range_hits\":"<<probes<<",\"support_hits\":"<<passed<<",\"prefix_live\":[";
    for(int p=0;p<=m.n;p++){
        vector<bool> live(size_t(1)<<p);
        for(U x:hits)live[x&mask(p)]=true;
        cout<<(p?",":"")<<count(live.begin(),live.end(),true);
    }
    cout<<"]}\n";
}
void splices(const Model& m){
    array<U,64> piv{},val{};
    for(int j=0;j<m.n;j++){
        U x=m.cols[j],v=U(1)<<j;
        while(x){
            int i=bit_width(x)-1;
            if(!piv[i]){piv[i]=x;val[i]=v;break;}
            x^=piv[i];v^=val[i];
        }
    }
    array<array<U,256>,8> invtab{};
    for(int k=0;k<m.n;k++){
        U x=U(1)<<k,v=0;
        while(x){int i=bit_width(x)-1;x^=piv[i];v^=val[i];}
        assert(m.mat(v)==(U(1)<<k));
        for(int b=0;b<256;b++)if((b>>(k%8))&1)invtab[k/8][b]^=v;
    }
    U target=m.origin;
    auto step=[&](int edge,bool back,U x){
        switch(edge){
          case 0:return (back?x-G:x+G)&m.m;
          case 1:case 9:return back==(edge==1)?unshift(x,m.a):shift(x,m.a);
          case 2:case 8:return (back==(edge==2)?inv(K1):K1)*x&m.m;
          case 3:case 7:return back==(edge==3)?unshift(x,m.b):shift(x,m.b);
          case 4:case 6:return (back==(edge==4)?inv(K2):K2)*x&m.m;
          default:
            if(!back)return m.mat(x)^target;
            x^=target;U v=0;
            for(int i=0;i<(m.n+7)/8;i++)v^=invtab[i][(x>>(8*i))&255];
            return v;
        }
    };
    for(int e=0;e<10;e++)for(U x:{U(0),m.m,m.origin})assert(step(e,true,step(e,false,x))==x);
    for(int start=0;start<10;start++)for(int depth=1;depth<10;depth++){
        auto eval=[&](U z){
            U l=z,r=z;
            for(int j=0;j<depth;j++)l=step((start+j)%10,false,l);
            for(int j=1;j<=10-depth;j++)r=step((start-j+10)%10,true,r);
            return pair(l,r);
        };
        mt19937_64 rng(8891+17*start+depth+m.n*31217);
        vector<Span> pairs(m.n*m.n),left(m.n),right(m.n);
        for(int t=0;t<192;t++){
            U z=rng()&m.m;auto v=eval(z);
            vector<U> der(m.n);
            for(int j=0;j<m.n;j++){
                auto w=eval(z^(U(1)<<j));left[j].add(w.first^v.first);right[j].add(w.second^v.second);
                der[j]=syndrome(w)^syndrome(v);
            }
            for(int i=0;i<m.n;i++)for(int j=0;j<i;j++){
                Span& s=pairs[i*m.n+j];if(s.rank==m.n)continue;
                s.add(der[i]^der[j]^syndrome(v)^syndrome(eval(z^(U(1)<<i)^(U(1)<<j))));
            }
        }
        vector<U> edges(m.n),strict(m.n);
        for(int i=0;i<m.n;i++)for(int j=0;j<m.n;j++)if(i!=j){
            if(pairs[max(i,j)*m.n+min(i,j)].rank==m.n)edges[i]|=U(1)<<j;
            Span s=left[j];for(U x:right[i].p)s.add(x);
            if(s.rank==m.n)strict[i]|=U(1)<<j;
        }
        // Each cut between chunks is witnessed if it crosses any certified full-rank edge.
        U reached=1;
        for(int i=0;i<m.n;i++){
            U old=reached;
            for(U q=old;q;q&=q-1)reached|=edges[countr_zero(q)];
            if(old==reached)break;
        }
        cout<<"{\"n\":"<<m.n<<",\"start\":"<<start<<",\"meet\":"<<(start+depth)%10
             <<",\"connected\":"<<(reached==m.m?"true":"false")<<",\"edges\":[";
        for(int i=0;i<m.n;i++)cout<<(i?",":"")<<edges[i];
        cout<<"],\"strict_edges\":[";
        for(int i=0;i<m.n;i++)cout<<(i?",":"")<<strict[i];
        cout<<"]}\n";
    }
}
int main(int argc,char** argv){
    if(argc!=3)return 2;
    int n=atoi(argv[2]);if(n<12||n>64)return 2;
    Model m(n);string cmd=argv[1];
    if(cmd=="matrix"){
        cout<<"{\"n\":"<<n<<",\"offset_seed\":"<<m.origin<<",\"one_delta\":"<<m.delta<<",\"B_columns\":[";
        for(int j=0;j<n;j++)cout<<(j?",":"")<<m.cols[j];
        cout<<"]}\n";
    }
    else if(cmd=="splices")splices(m);
    else if(cmd=="smallfaces")small_faces(m);
    else if(cmd=="physical")physical_last(m);
    else if(cmd=="fine" && n<=24)fine_census(m);
    else if(cmd=="neutral" && n==64)neutral(m);
    else if(cmd=="graph")graph(m);
    else if(cmd=="coarse64" && n==64)coarse64(m);
    else if(cmd=="lastcarry")lastcarry(m);
    else if(cmd=="products")products(m);
    else if(cmd=="edges")edges(m);
    else if(cmd=="fibers"&&n<=24)fibers(m);
    else return 2;
}
