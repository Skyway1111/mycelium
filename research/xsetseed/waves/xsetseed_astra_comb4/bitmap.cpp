// Exact Boolean support for the first modular differential, split at a carry boundary.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <string>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <vector>

using U = uint64_t;
using Mask = uint16_t;
using Matrix = std::array<Mask,16>;
using Row = std::vector<U>;
constexpr U G = 0x9e3779b97f4a7c15ULL;
U lowmask(int n) { return n==64 ? ~U(0) : (U(1)<<n)-1; }
template<class V> struct Hash {
    size_t operator()(const V& v) const {
        U h=0x243f6a8885a308d3ULL;
        for(auto x:v) h=(h^x)*0x9e3779b97f4a7c15ULL;
        return h;
    }
};
template<class V> struct Intern {
    std::unordered_map<V,int,Hash<V>> ids;
    std::vector<V> list;
    int add(const V& v) {
        auto [it,added]=ids.try_emplace(v,int(list.size()));
        if(added) list.push_back(v);
        return it->second;
    }
};
using Step=std::array<std::array<Mask,16>,2>;
int state(int gl,int gm,int dl,int dm) { return gl+2*gm+4*dl+8*dm; }
Step transitions(int j,int a,U high,bool backward) {
    Step table{};
    int g0=(G>>j)&1,g1=(G>>(a+j))&1,d1=(high>>j)&1;
    for(int s=0;s<16;s++) for(int raw=0;raw<4;raw++){
        int l=raw&1,m=raw>>1;
        int h0=l+g0+(s&1),h1=m+g1+((s>>1)&1);
        int v0=l^m, vh0=(h0^h1)&1;
        int d0=vh0^v0^((s>>2)&1);
        int z0=v0+d0+((s>>2)&1),z1=m+d1+((s>>3)&1);
        if(((z1^h1)&1)!=0) continue;
        int next=state(h0>>1,h1>>1,z0>>1,z1>>1);
        if(backward) table[d0][next]|=1U<<s;
        else table[d0][s]|=1U<<next;
    }
    return table;
}
struct Layer { Intern<Matrix> classes; std::vector<int> digit; };
Layer start(int a,int r,U high) {
    int mask=lowmask(r);
    std::vector<Matrix> base(mask+1);
    for(int end=0;end<16;end++) for(int l=0;l<=mask;l++)
      for(int m=0;m<=mask;m++) for(int top=0;top<=mask;top++){
        int h0=l+(G&mask),h1=m+((G>>a)&mask)+(end&1);
        int h2=top+((G>>(2*a))&mask)+((end>>1)&1);
        int v0=l^m, d0=(((h0^h1)&mask)-v0)&mask;
        int q0=v0+d0,q1=(m^top)+(high&mask)+((end>>2)&1);
        int q2=top+((high>>a)&mask)+((end>>3)&1);
        if(((q1^h1^h2)&mask) || ((q2^h2)&mask)) continue;
        base[d0][end]|=1U<<state(h0>>r,h1>>r,q0>>r,q1>>r);
    }
    Layer result;
    for(auto& v:base) result.digit.push_back(result.classes.add(v));
    return result;
}
Layer advance(const Layer& in,const Step& step,bool backwards) {
    Layer out;
    std::vector<std::array<int,2>> changes;
    for(auto& v:in.classes.list) {
        std::array<int,2> ids;
        for(int bit=0;bit<2;bit++){
            Matrix w{};
            for(int e=0;e<16;e++) for(unsigned s=v[e];s;s&=s-1)
                w[e]|=step[bit][std::countr_zero(s)];
            ids[bit]=out.classes.add(w);
        }
        changes.push_back(ids);
    }
    size_t n=in.digit.size();
    out.digit.resize(n*2);
    for(size_t i=0;i<n;i++) for(int b=0;b<2;b++)
        out.digit[backwards?2*i+b:i+b*n]=changes[in.digit[i]][b];
    return out;
}
int main(int argc,char** argv) {
    int n=argc>1?std::atoi(argv[1]):12;
    if(n<12 || n>64) return 2;
    int a=(30*n+32)/64,r=n-2*a,cut=(a+r)/2;
    if(r<0 || r>6 || a<=r) return 2;
    int k=n-a+2;
    U bound=2*lowmask(n-a),wordmask=lowmask(n),g=G&wordmask;
    U lo=(g-bound)&wordmask,h0=lo>>a;
    U blocks=((lo&lowmask(a))+2*bound)/(U(1)<<a)+1;
    int rowbits=1<<cut,words=(rowbits+63)/64;
    Row blank(words);
    Intern<Row> rows;
    int zero=rows.add(blank);
    std::vector<int> index(size_t(1)<<(k-cut),zero);
    for(U offset=0;offset<blocks;offset++){
        U h=(h0+offset)&lowmask(n-a);
        Layer left=start(a,r,h),right;
        Matrix id{};
        for(int i=0;i<16;i++) id[i]=1U<<i;
        right.digit.push_back(right.classes.add(id));
        for(int j=r;j<cut;j++) left=advance(left,transitions(j,a,h,false),false);
        for(int j=a-1;j>=cut;j--) right=advance(right,transitions(j,a,h,true),true);
        std::array<Row,256> slot;
        for(auto& v:slot) v.resize(words);
        for(int i=0;i<rowbits;i++){
            auto& m=left.classes.list[left.digit[i]];
            for(int e=0;e<16;e++) for(unsigned s=m[e];s;s&=s-1)
                slot[16*e+std::countr_zero(s)][i/64]|=U(1)<<(i%64);
        }
        std::vector<int> ids;
        for(auto& m:right.classes.list){
            Row bits(words);
            for(int e=0;e<16;e++) for(unsigned s=m[e];s;s&=s-1){
                auto& v=slot[16*e+std::countr_zero(s)];
                for(int w=0;w<words;w++) bits[w]|=v[w];
            }
            ids.push_back(rows.add(bits));
        }
        for(size_t j=0;j<right.digit.size();j++){
            auto& target=index[(((h&lowmask(k-a))<<(a-cut))|j)];
            int other=ids[right.digit[j]];
            if(target==zero || target==other) target=other;
            else if(other!=zero){
                Row v=rows.list[target];
                for(int w=0;w<words;w++) v[w]|=rows.list[other][w];
                target=rows.add(v);
            }
        }
    }
    // Replay every seed on toy words, including exact membership of absentees.
    if(n<=24){
        std::vector<bool> seen(size_t(1)<<k);
        for(U u=0;u<=wordmask;u++){
            U v=(u+g)&wordmask;
            U d=((v^(v>>a))-(u^(u>>a)))&wordmask;
            seen[d&lowmask(k)]=true;
        }
        for(size_t d=0;d<seen.size();d++){
            auto& bits=rows.list[index[d>>cut]];
            assert(seen[d]==bool((bits[(d&lowmask(cut))/64]>>((d&lowmask(cut))%64))&1));
        }
    }
    std::vector<U> sizes(k+1);
    size_t orig_rows=rows.list.size(),orig_slots=index.size();
    for(int width=k;width>=cut;width--){
        std::vector<U> freq(rows.list.size());
        for(auto i:index) freq[i]++;
        for(size_t i=0;i<freq.size();i++) if(freq[i]){
            U pop=0;
            for(U word:rows.list[i]) pop+=std::popcount(word);
            sizes[width]+=pop*freq[i];
        }
        if(argc>2 && (width==k || width==32)){
            std::string path=std::string(argv[2])+std::to_string(width)+".bin";
            std::ofstream f(path,std::ios::binary);
            // On-disk lookup format for a little-endian machine.
            assert(std::endian::native==std::endian::little && rows.list.size()<=256);
            auto put=[&](U value){f.write(reinterpret_cast<const char*>(&value),8);};
            for(U v:std::array<U,5>{U(n),U(width),U(cut),U(rows.list.size()),U(index.size())})put(v);
            for(auto& row:rows.list)for(U v:row)put(v);
            for(auto id:index)f.put(char(id));
            assert(f.good());
        }
        if(width==cut) break;
        size_t half=index.size()/2;
        std::unordered_map<U,int> cache;
        for(size_t i=0;i<half;i++){
            int x=index[i],y=index[i+half];
            if(x==y || y==zero) continue;
            if(x==zero) { index[i]=y; continue; }
            U key=(U(std::min(x,y))<<32)|std::max(x,y);
            auto [it,added]=cache.try_emplace(key);
            if(added){
                Row v=rows.list[x];
                for(int w=0;w<words;w++) v[w]|=rows.list[y][w];
                it->second=rows.add(v);
            }
            index[i]=it->second;
        }
        index.resize(half);
    }
    for(int width=0;width<cut;width++){
        std::vector<bool> seen(size_t(1)<<width);
        auto& v=rows.list[index[0]];
        for(int i=0;i<rowbits;i++) if((v[i/64]>>(i%64))&1) seen[i&lowmask(width)]=true;
        sizes[width]=std::count(seen.begin(),seen.end(),true);
    }
    std::cout<<"{\"n\":"<<n<<",\"k\":"<<k<<",\"cut\":"<<cut
       <<",\"dictionary_rows\":"<<orig_rows<<",\"row_words\":"<<words
       <<",\"index_slots\":"<<orig_slots<<",\"prefix_support\":[";
    for(int i=0;i<=k;i++) std::cout<<(i?",":"")<<sizes[i];
    std::cout<<"]}\n";
}
