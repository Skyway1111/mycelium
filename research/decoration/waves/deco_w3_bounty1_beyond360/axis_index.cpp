#define INDEX_LIBRARY
#include "verify_join.cpp"
template<int N,int B> struct Index {
    using W=Join<N,B>;
    static constexpr int R=W::R,h=W::h;
    static constexpr U M=mask(N-4),J=U(1)<<W::r, sigs=U(1)<<(2*h-1);
    static constexpr U error=(2*J+1)*mask(N-W::c)+(J-1)+(U(2)<<W::H)+(U(R-1)<<(W::m-4));
    W geometry;std::vector<unsigned char> order;std::vector<U> left,right,answers;
    std::array<U,R> delta;
    U probes=0,postings=0,checks=0;
    Index(U d):geometry(d,1,0,false),order(sigs*sigs*R),left(sigs*R),right(sigs*R){
        U init=d^Ref::kSilver;
        for(int q=0;q<R;q++)delta[q]=(((init^(U(q)<<W::j))&mask(N))>>4)-((init&mask(N))>>4);
        for(U sig=0;sig<sigs;sig++)for(int q=0;q<R;q++){
            U t=((sig% (U(1)<<(h-1)))+Ref::kMix1*q)&mask(h);
            U f=Ref::kMix2*((t<<W::j)|(((sig>>(h-1))^t)<<W::s));
            left[sig*R+q]=(J+1)*f-delta[q];right[sig*R+q]=J*f;
        }
        for(U l=0;l<sigs;l++)for(U r=0;r<sigs;r++){
            auto it=order.begin()+(l*sigs+r)*R;
            for(int q=0;q<R;q++)it[q]=q;
            std::sort(it,it+R,[&](int a,int b){return score(l,r,a)<score(l,r,b);});
        }
    }
    U score(U l,U r,int q)const{return (left[l*R+q]+right[r*R+q])&M;}
    static auto part(U base,int k,int off){
        auto v=W::anchor(base,k,off);
        U d=v.sig>>h,t=v.sig&mask(h),top=t&(U(1)<<(h-1));
        v.sig=((d^top)<<(h-1))|(t^top);return v;
    }
    void tile(U base){
        using A=typename W::Anchor;
        U tr=(base+Ref::kGolden)&mask(N);
        int dp=(tr>>W::m)%R;
        std::array<A,R> lhs;for(int k=0;k<R;k++)lhs[k]=part(base,k,0);
        for(int a=0;a<2;a++){
            U piv=((tr&~(U(R-1)<<W::m))+(U(a)<<(W::m+B)))&mask(N);
            int dq=(piv>>W::j)%R;
            std::array<std::array<A,R>,2> rhs;
            for(int b=0;b<2;b++){
                U o=((piv&~(U(R-1)<<W::j))+(U(b)<<(W::j+B)))&mask(N);
                for(int l=0;l<R;l++)rhs[b][l]=part(o,l,dq-b*R);
            }
            for(auto g:geometry.charts.at({dp,dq,a})){
                ++probes;auto l=lhs[g.k],r=rhs[g.carry][g.l];
                U center=(((base^geometry.dec^Ref::kSilver)&mask(N))>>4)-(J+1)*l.z-J*r.z;
                auto begin=order.begin()+(l.sig*sigs+r.sig)*R,end=begin+R;
                auto feed=[&](auto start,auto stop){
                    postings+=stop-start;for(;start!=stop;++start){int q=*start;
                        if((g.members>>q)&1){++checks;
                            U w=((base|(U(q)<<W::j)|(U(q^g.k)<<W::m))^Ref::kSilver)&mask(N);
                            if(W::forward(w,1,0)==geometry.dec)answers.push_back(w);}
                    }
                };
                if constexpr(error>=M/2+1)feed(begin,end);
                else{
                    U low=(center-error)&M,high=(center+error)&M;
                    auto lt=[&](int q,U tag){return score(l.sig,r.sig,q)<tag;};
                    auto i=std::lower_bound(begin,end,low,lt);
                    auto j=std::lower_bound(begin,end,high+1,lt);
                    if(low<=high)feed(i,j);else{feed(i,end);feed(begin,j);}
                }
            }
        }
    }
};
template<int N,int B> void run(U seed,U limit){
    using W=Join<N,B>;using I=Index<N,B>;Index<N,B> index(W::reference(seed,1,0));
    U raw=(seed^Ref::kSilver)&mask(N),base=raw&~W::fields,free=mask(N)&~(31|W::fields);
    U off=0,tiles=0;std::vector<U> ref;
    do{U bb=base^off;index.tile(bb);++tiles;
        for(int p=0;p<W::R;p++)for(int q=0;q<W::R;q++){
            U w=((bb|(U(p)<<W::m)|(U(q)<<W::j))^Ref::kSilver)&mask(N);
            if(W::reference(w,1,0)==index.geometry.dec)ref.push_back(w);}
        off=(off-free)&free;
    }while(off&&tiles<limit);
    std::sort(index.answers.begin(),index.answers.end());std::sort(ref.begin(),ref.end());
    assert(ref==index.answers && std::binary_search(ref.begin(),ref.end(),seed));
    printf("%d,%d,%zu,%llu,%llu,%llu,%llu,%zu,",N,B,index.order.size(),(unsigned long long)(tiles*W::R*W::R),
           (unsigned long long)index.probes,(unsigned long long)index.postings,(unsigned long long)index.checks,ref.size());
    for(auto w:ref)printf("%llu ",(unsigned long long)w);puts("");fflush(stdout);
}
int main(int argc,char** argv){
    puts("n,b,index_bytes,candidates,probes,raw_postings,checks,matches,seeds");
    run<16,2>(1000,~U(0));if(argc>1)return 0;
    run<20,3>(975143,~U(0));run<24,3>(2718281,~U(0));run<28,3>(0xdef1234,~U(0));
    run<32,3>(0x789abcde,~U(0));run<64,2>(1000,32768);
}
