// Exact shifted-grid work for the nonuniform cleared anchors.
#define main clearcount_driver
#include "clearcount.cpp"
#undef main
#include <gmpxx.h>
using Z=mpz_class;
using Mom=std::array<Z,4>;
using Small=std::array<W,4>;
Z big(W x){Z v;mpz_import(v.get_mpz_t(),1,1,sizeof(x),0,0,&x);return v;}
constexpr long binom[4][4]={{1},{1,1},{1,2,1},{1,3,3,1}};
struct FastMoments:Weights {
    int degree;U P;
    std::vector<Small> tab;
    struct Label {U t,off;Mom neg,wrap,coef[2][4];};std::vector<Label> labels;
    Mom period_mom;
    FastMoments(int n,int k,int b,int deg):Weights(n,k,b),degree(deg),P(M*radix),tab(1+M/step){
        Small cur{};U z=0;
        for(U i=0;i<M;++i,z+=K1){
            if(!(i&(step-1)))tab[i/step]=cur;
            W v=weight(z&(M-1));for(int j=0;j<=degree;++j){cur[j]+=v;v*=i;}
        }
        tab.back()=cur;
        for(auto [t,off,w]:lows){
            Label l{};l.t=t;l.off=off;
            auto initial=at(off);auto last=at(M);
            for(int wrap=0;wrap<2;++wrap){
                Z shift=Z((unsigned long)t)-Z((unsigned long)radix)*(unsigned long)off+(unsigned long)(wrap*P);
                Z power[4]={1,shift,shift*shift,shift*shift*shift};
                for(int j=0;j<=degree;++j)for(int h=0;h<=j;++h){
                    l.coef[wrap][j][h]=power[j-h]*(unsigned long)w*binom[j][h];
                    l.coef[wrap][j][h]<<=h*std::countr_zero(radix);
                    if(!wrap){
                        l.neg[j]-=l.coef[0][j][h]*initial[h];
                        l.wrap[j]+=l.coef[0][j][h]*last[h];
                    }
                }
            }
            for(int j=0;j<=degree;++j)l.wrap[j]+=l.neg[j];
            labels.push_back(std::move(l));
        }
        period_mom=partial_mom(P);
    }
    Mom at(U p)const{
        U i=p&-step,z=K1*i;Small s=tab[i/step];
        for(;i<p;++i,z+=K1){
            W v=weight(z&(M-1));for(int j=0;j<=degree;++j){s[j]+=v;v*=i;}
        }Mom ans;for(int j=0;j<=degree;++j)ans[j]=big(s[j]);return ans;
    }
    Mom partial_mom(U x)const{
        Mom out{};
        for(auto& l:labels){
            U lim=x<=l.t?0:1+(x-l.t-1)/radix;
            U i=l.off+lim;int wrap=i>=M;
            auto s=at(i&(M-1));
            for(int j=0;j<=degree;++j){
                out[j]+=wrap?l.wrap[j]:l.neg[j];
                for(int h=0;h<=j;++h)mpz_addmul(out[j].get_mpz_t(),l.coef[wrap][j][h].get_mpz_t(),s[h].get_mpz_t());
            }
        }return out;
    }
    Mom cumulative(U x)const{
        Mom rem=partial_mom(x&(P-1)),out{};
        unsigned long z=x/P;Z powers[4];powers[0]=1;Z base=(unsigned long)(z*P);
        for(int j=1;j<=degree;++j)powers[j]=powers[j-1]*base;
        Z sums[4];sums[0]=z;sums[1]=Z(z)*(z-1)/2;
        sums[2]=Z(z)*(z-1)*(2*z-1)/6;sums[3]=sums[1]*sums[1];
        for(int j=0;j<=degree;++j)sums[j]<<=j*std::countr_zero(P);
        for(int j=0;j<=degree;++j)for(int h=0;h<=j;++h)
            out[j]+=binom[j][h]*(sums[j-h]*period_mom[h]+powers[j-h]*rem[h]);
        return out;
    }
};
struct Ramp{U value,end;long slope;};
Ramp ramp(U x,U q,U h,U m){
    if(!h)return {1,m,0};U t=(W(q)*x)&(m-1),bound,v;long slope=0;
    if(t<h){v=h;bound=h;}
    else if(t<2*h){v=2*h-t;bound=2*h;slope=-long(q);}
    else if(t<m-2*h){v=0;bound=m-2*h;}
    else if(t<m-h){v=t-(m-2*h);bound=m-h;slope=q;}
    else{v=h;bound=m;}
    return {v,q?std::min(m,x+1+(bound-t-1)/q):m,slope};
}
int main(int argc,char**){
    int n,k;std::array<U,3> q,r;
    while(std::cin>>n>>k>>q[0]>>r[0]>>q[1]>>r[1]>>q[2]>>r[2]){
        int b=(27*n+32)/64;if(k>n-2*b||(argc==1&&(n!=64||k<4||k>10)))continue;
        U m=1ull<<(n-k),probes=1;int deg=0;Z volume=1;
        std::array<U,3> h;
        for(int j=0;j<3;++j){
            h[j]=std::bit_ceil(std::max(1ull,r[j]));U bins=m/h[j];probes*=std::min(3ull,bins);
            if(bins<=2)h[j]=0;else{++deg;volume*=(unsigned long)h[j];}
        }
        if(!deg){std::cout<<n<<' '<<k<<' '<<probes<<" 1 1"<<std::endl;continue;}
        FastMoments wm(n,k,b,deg);
        Z denom=big(W(wm.A)*wm.A*wm.B*wm.B*wm.B);volume*=denom;
        if(wm.cumulative(m)[0]!=denom)throw std::runtime_error("weighted period check failed");
        Z total=0;U old_x=~0ull;Mom old{};
        for(U x=0;x<m;){
            std::array<Ramp,3> a;U end=m;bool zero=false;
            for(int j=0;j<3;++j){a[j]=ramp(x,q[j],h[j],m);end=std::min(end,a[j].end);zero|=!a[j].value&&!a[j].slope;}
            if(!zero){
                if(old_x!=x)old=wm.cumulative(x);
                Mom right=wm.cumulative(end),poly{};poly[0]=1;int d=0;
                for(auto v:a){
                    Z constant=Z((unsigned long)v.value)-v.slope*Z((unsigned long)x);
                    if(v.slope){++d;for(int j=d;j>0;--j)poly[j]=poly[j]*constant+poly[j-1]*v.slope;}
                    else for(int j=1;j<=d;++j)poly[j]*=constant;
                    poly[0]*=constant;
                }
                for(int j=0;j<=d;++j)total+=poly[j]*(right[j]-old[j]);
                old=std::move(right);old_x=end;
            }x=end;
        }
        mpq_class frac(total,volume);frac.canonicalize();
        std::cout<<n<<' '<<k<<' '<<probes<<' '<<frac.get_num()<<' '<<frac.get_den()<<std::endl;
    }
}

