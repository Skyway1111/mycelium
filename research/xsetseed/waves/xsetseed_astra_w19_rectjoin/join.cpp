// Affine section and whole-domain rectangle join. The independent oracle scans the requested section.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type"
#define main wave3_driver
#include "../xsetseed_astra_w3_lll/solver.cpp"
#undef main
#pragma GCC diagnostic pop
#include <map>
#include <set>

struct Mix : Model {
    U k1,k2,i1,i2;
    Mix(int n,U x,U y):Model(n),k1(x),k2(y),i1(inv(x)),i2(inv(y)) {}
    U forward(U v) const {v&=m;v=((v^(v>>a))*k1)&m;return ((v^(v>>b))*k2)&m;}
    U reverse(U v) const {return unshift((unshift((v*i2)&m,b)*i1)&m,a);}
};
using Codes=std::vector<int>;
struct Factor {
    std::vector<std::pair<int,int>> spans;
    std::array<std::vector<Codes>,2> keys;
    unsigned extract(U v) const {
        unsigned result=0;int off=0;
        for(auto [h,w]:spans) {result|=unsigned((v>>h)&mask(w))<<off;off+=w;}
        return result;
    }
};
struct Index {
    U low,seen,stride;
    std::vector<std::pair<U,int>> axes;
    std::vector<Factor> factors;
    Vec cell(U v) const {
        Vec out{};
        for(size_t i=0;i<axes.size();++i) {
            auto [q,s]=axes[i]; out[i]=s==64?0:((q*v)&low)>>s;
        }
        return out;
    }
    std::vector<Vec> neighbors(Vec v) const {
        std::vector<Vec> cells{v};
        for(size_t j=0;j<axes.size();++j) {
            auto shift=axes[j].second;U last=shift==64?0:low>>shift;
            size_t length=cells.size();
            for(size_t i=0;i<length;++i) {
                auto next=cells[i];
                if(last){next[j]=(v[j]+1)&last;cells.push_back(next);}
                if(last>1){next[j]=(v[j]-1)&last;cells.push_back(next);}
            }
        }
        return cells;
    }
};
struct Tag {Vec cell; U raw;};
bool intersect(const Codes& a,const Codes& b) {
    auto i=a.begin(),j=b.begin();
    while(i!=a.end() && j!=b.end()) {
        if(*i==*j)return true;
        if(*i<*j)++i;else ++j;
    }
    return false;
}
template<class Emit>
void labels(const Index& ix,int side,U raw,size_t pos,Codes& key,const Emit& emit) {
    if(pos==ix.factors.size()){emit(key);return;}
    const auto& f=ix.factors[pos];
    for(int id:f.keys[side][f.extract(raw)]){
        key.push_back(id);labels(ix,side,raw,pos+1,key,emit);key.pop_back();
    }
}
struct Counts {U posts=0,tests=0,lifts=0;};
std::set<U> join(const Mix& f,const Index& ix,const Split& split,Pair base,int bits,Counts& work) {
    int g=split.k,len=1<<(g-split.shared);
    std::vector<Pair> left(len),right(len),shared(1<<split.shared);
    for(int i=0;i<len;++i) {
        left[i]=at(split.axes,U(i)<<split.shared);
        right[i]=at(split.axes,U(i)<<g);
    }
    for(size_t i=0;i<shared.size();++i)shared[i]=at(split.axes,i);
    auto tag=[&](U x,int side){
        U y=f.unshift((x*f.i2)&ix.low,f.b),v=(y&ix.seen)*f.i1;
        return Tag{ix.cell(v-(side?ix.stride:0)),v};
    };
    std::set<U> answers;
    Wide blocks=Wide(1)<<(bits-split.inner);
    for(Wide block=0;block<blocks;++block) {
        auto verify=[&](int i,int j){
            Pair candidate=base^left[i]^right[j];
            for(auto both:shared) {
                auto pair=candidate^both;++work.lifts;
                U u=f.reverse(pair.l);
                if(f.forward(u+ix.stride)==pair.h)answers.insert(u);
            }
        };
        if(len==1) {
            auto a=tag(base.l,0),b=tag(base.h,1);
            bool ok=true;
            for(size_t i=0;i<ix.axes.size();++i){
                int shift=ix.axes[i].second;U last=shift==64?0:ix.low>>shift;
                U d=(a.cell[i]-b.cell[i])&last;
                if(std::min(d,(-d)&last)>1){ok=false;break;}
            }
            if(ok)for(const auto& factor:ix.factors){
                ++work.tests;
                if(!intersect(factor.keys[0][factor.extract(a.raw)],factor.keys[1][factor.extract(b.raw)])){
                    ok=false;break;
                }
            }
            if(ok)verify(0,0);
        } else {
            std::map<std::pair<Vec,Codes>,std::vector<int>> posts;
            Codes key;
            for(int i=0;i<len;++i){
                auto t=tag(base.l^left[i].l,0);
                labels(ix,0,t.raw,0,key,[&](const Codes& code){
                    posts[{t.cell,code}].push_back(i);++work.posts;
                });
            }
            for(int j=0;j<len;++j){
                auto t=tag(base.h^right[j].h,1);
                auto cells=ix.neighbors(t.cell);
                labels(ix,1,t.raw,0,key,[&](const Codes& code){
                    for(auto c:cells){
                        ++work.tests;auto it=posts.find({c,code});
                        if(it!=posts.end())for(int i:it->second)verify(i,j);
                    }
                });
            }
        }
        if(block+1<blocks)base=base^split.axes[split.inner+std::countr_zero(U(block+1))];
    }
    return answers;
}
int main(int argc,char** argv) try {
    if(argc!=2)throw std::runtime_error("provide a case path");
    std::ifstream in(argv[1]);
    int n,g,bits;U state,G,k1,k2;std::string kind;
    in>>n>>g>>bits>>state>>kind>>G>>k1>>k2;
    if(n<8 || n>64 || g<0 || g>20 || bits<0 || bits>n || !(k1&k2&1))throw std::runtime_error("invalid dimensions");
    Mix f(n,k1,k2);Index ix{mask(n-g),0,G,{},{}};
    int na,nf;in>>ix.seen>>na;
    if(na<1 || na>3)throw std::runtime_error("axis count");
    for(int i=0;i<na;++i){U q;int s;in>>q>>s;if(s<0||s>64)throw std::runtime_error("axis width");ix.axes.emplace_back(q,s);}
    in>>nf;
    for(int j=0;j<nf;++j){
        Factor factor;int blocks,width=0;in>>blocks;
        for(int i=0;i<blocks;++i){
            int h,l;in>>h>>l;
            if(h<0||l<=0||h+l>n-f.a||(ix.seen&mask(h+l))!=mask(h+l))throw std::runtime_error("unobservable block");
            factor.spans.emplace_back(h,l);width+=l;
        }
        if(width>25)throw std::runtime_error("native finite table exceeds 25 bits");
        for(auto& table:factor.keys){
            table.resize(1u<<width);
            for(auto& row:table){int len;in>>len;if(len<0)throw std::runtime_error("negative key count");
                row.resize(len);for(int& key:row)in>>key;
                if(!std::is_sorted(row.begin(),row.end()))throw std::runtime_error("unordered keys");
            }
        }
        ix.factors.push_back(std::move(factor));
    }
    std::vector<Row> rows(n);
    U plant=randword(state)&f.m;
    Pair planted{.h=f.forward(plant+G),.l=f.forward(plant)};
    if(kind=="file")for(auto& r:rows)in>>r.l>>r.h>>r.t;
    else {
        rows=sample(n,state,kind=="empty"?"overlap":kind,planted);
        if(kind=="empty")rows[0].t^=1;
    }
    if(!in)throw std::runtime_error("invalid case file");
    auto graph=eliminate(rows,n);Split split(n,g,graph.axes);
    if(bits<split.inner)throw std::runtime_error("short affine section");
    Pair origin=kind=="empty"||kind=="file"?graph.origin:planted;
    if(kind!="empty" && kind!="file")origin=origin^at(split.axes,randword(state)&mask(bits));
    Counts work;auto found=join(f,ix,split,origin,bits,work);
    if(kind=="file"){for(U v:found)std::cout<<v<<'\n';return 0;}
    std::set<U> reference;Wide end=Wide(1)<<bits;
    if(bits==n){
        U lut[2][8][256]{},target=0;
        for(int r=0;r<n;++r){
            target|=U(rows[r].t)<<r;
            for(int b=0;b<n;++b)for(int side:{0,1})
                lut[side][b/8][1<<(b%8)]|=(((side?rows[r].h:rows[r].l)>>b)&1)<<r;
        }
        for(auto& side:lut)for(auto& byte:side)for(int v=1;v<256;++v)
            if(v&(v-1))byte[v]=byte[v&(v-1)]^byte[v&-v];
        for(Wide z=0;z<end;++z){
            U u=U(z),l=f.forward(u),h=f.forward(u+G),t=0;
            for(int j=0;j<(n+7)/8;++j){t^=lut[0][j][l&255]^lut[1][j][h&255];l>>=8;h>>=8;}
            if(t==target)reference.insert(u);
        }
    } else {
        Pair pt=origin;
        for(Wide i=0;i<end;++i){
            U u=(f.reverse(pt.h)-G)&f.m;
            if(f.forward(u)==pt.l)reference.insert(u);
            if(i+1<end)pt=pt^split.axes[std::countr_zero(U(i+1))];
        }
    }
    if(kind!="empty" && !reference.contains(plant))throw std::runtime_error("planted seed missing from oracle");
    if(found!=reference)throw std::runtime_error("sorted answer sets differ");
    std::cout<<n<<','<<g<<','<<bits<<','<<kind<<','<<nf<<','<<work.posts<<','<<work.tests<<','<<work.lifts<<','<<found.size()<<'\n';
} catch(const std::exception& ex){std::cerr<<ex.what()<<'\n';return 1;}
