#define main features_main
#include "features.cpp"
#undef main
#include <fstream>
constexpr unsigned primes[]={998244353,1004535809,469762049,1224736769};
unsigned power(unsigned x,unsigned e,unsigned p){
    unsigned r=1;for(;e;e>>=1,x=U(x)*x%p)if(e&1)r=U(r)*x%p;return r;
}
void transform(std::vector<unsigned>& a,int n,unsigned p,bool inverse){
    std::vector<unsigned> t(n);
    for(int stride=1;stride<=n*n;stride*=n){
        for(int base=0;base<int(a.size());base+=stride*n)for(int lane=0;lane<stride;lane++){
            for(int i=0,j=0;i<n;i++){
                t[j]=a[base+lane+i*stride];
                int b=n/2;while(b&&(j&b)){j^=b;b/=2;}j^=b;
            }
            for(int d=2;d<=n;d*=2){
                unsigned step=power(3,(p-1)/d,p);if(inverse)step=power(step,p-2,p);
                for(int i=0;i<n;i+=d){unsigned w=1;for(int j=0;j<d/2;j++){
                    unsigned x=t[i+j],y=U(w)*t[i+j+d/2]%p;
                    t[i+j]=x+y>=p?x+y-p:x+y;t[i+j+d/2]=x>=y?x-y:x+p-y;w=U(w)*step%p;
                }}
            }
            unsigned div=inverse?power(n,p-2,p):1;
            for(int i=0;i<n;i++)a[base+lane+i*stride]=U(t[i])*div%p;
        }
    }
}
std::array<I128,4> joinCounts(const std::vector<U>& left,const std::vector<U>& right,
                               const std::vector<U>& mask,int B){
    std::vector<U> projected(B*B);for(size_t i=0;i<mask.size();i++)projected[i/B]|=mask[i];
    std::array<I128,4> result{};I128 modulus=1;
    for(unsigned p:primes){
        std::vector<unsigned> l(mask.size()),r(mask.size());
        for(int a=0;a<B;a++)for(int b=0;b<B;b++)for(int c=0;c<B;c++){
            int i=(a*B+b)*B+c,rev=(((-a&(B-1))*B+(-b&(B-1)))*B)+(-c&(B-1));
            l[rev]=left[i]%p;r[i]=right[i]%p;
        }
        transform(l,B,p,false);transform(r,B,p,false);
        for(size_t i=0;i<r.size();i++)r[i]=U(r[i])*l[i]%p;
        transform(r,B,p,true);std::array<U,4> sum{};
        for(size_t i=0;i<r.size();i++){sum[0]+=r[i];if(mask[i])sum[1]+=r[i];sum[2]+=U(r[i])*std::popcount(mask[i]);sum[3]+=U(r[i])*std::popcount(projected[i/B]);}
        for(int i=0;i<4;i++){
            U delta=(sum[i]%p+p-unsigned(result[i]%p))%p;
            result[i]+=modulus*(delta*power(modulus%p,p-2,p)%p);
        }
        modulus*=p;
    }
    U mass=std::accumulate(left.begin(),left.end(),0ull);
    if(I128(mass)*mass*64>=modulus||result[0]!=I128(mass)*mass)throw std::runtime_error("CRT range or mass");
    if(B<=8){
        I128 checked=0;
        for(int i=0;i<B*B*B;i++)for(int j=0;j<B*B*B;j++){
            int a=(j/(B*B)-i/(B*B))&(B-1),b=(j/B-i/B)&(B-1),c=(j-i)&(B-1);
            checked+=I128(left[i])*right[j]*std::popcount(mask[(a*B+b)*B+c]);
        }
        if(result[2]!=checked)throw std::runtime_error("literal pair convolution");
    }
    return result;
}
int main(int argc,char**argv)try{
    if(argc!=5&&argc!=6)return 2;int k=std::stoi(argv[1]),e=std::stoi(argv[2]),B=std::stoi(argv[3]),splits=std::stoi(argv[4]);
    if(k<7||k>10||e<1||e>k-3||k-3<e||!std::has_single_bit(unsigned(B))||B<8||B>64||splits<1||splits>16)return 2;
    U m=1ull<<(64-k),P=m<<e,scale=P>>32;
    int d=(1<<k)-1,unit=1<<(k-3),bits=std::countr_zero(P)-std::countr_zero(unsigned(B));
    auto ax=makeAxes(k,e);
    std::array<long long,3> step1{},step2{};
    auto center=[&](U z){return (long long)((z+m/2)&(m-1))-(long long)(m/2);};
    for(int i=0;i<3;i++){step1[i]=center(qs[i]*I1<<(64-k-27));step2[i]=center(qs[i]*I1<<(64-k-54));}
    U top[15][15]{};
    for(int l=0;l<8;l++)for(int h=0;h<8;h++)for(int v=0;v<8;v++)for(int w=0;w<8;w++)
        top[h-l+7][(h^w)-(l^v)+7]|=1ull<<(8*v+w);
    // Per-slab exact inclusive lower and upper cell differences, rounded outward.
    std::vector<std::array<I128,3>> low(splits),high(splits);
    constexpr long long minus=23610424336ll,extent=49392123889ll;
    for(int t=0;t<splits;t++)for(int j=0;j<3;j++){
        I128 lo=-minus+extent*t/splits,hi=-minus+extent*(t+1)/splits-1,err=I128(qs[j]+1)*scale;
        low[t][j]=qs[j]*lo-err;high[t][j]=qs[j]*hi+err;
    }
    std::vector<U> mask(B*B*B);
    for(int a=-d;a<=d;a++)for(int b=-d;b<=d;b++){
        int x=a>>(k-3),y=b>>(k-3);U profiles=0;
        for(int h=x;h<=x+bool(a&(unit-1));h++)for(int l=y;l<=y+bool(b&(unit-1));l++)
            if(std::abs(h)<8&&std::abs(l)<8)profiles|=top[h+7][l+7];
        if(!profiles)continue;
        std::array<I128,3> adjustment{};
        for(int j=0;j<3;j++)adjustment[j]=-I128(a)*step1[j]-I128(b)*step2[j];
        for(int t=0;t<splits;t++){
            Shape l{},h{};for(int j=0;j<3;j++){
                l[j]=(low[t][j]+adjustment[j])>>bits;h[j]=-((-(high[t][j]+adjustment[j]))>>bits);
                h[j]=std::min(h[j],l[j]+B-1);
            }
            for(int i=l[0];i<=h[0];i++)for(int j=l[1];j<=h[1];j++)for(int n=l[2];n<=h[2];n++)
                mask[(((i&(B-1))*B+(j&(B-1)))*B)+(n&(B-1))]|=profiles;
        }
    }
    // For right bins use floor(qG/scale), with the signed displacement already in the table.
    for(int f=0;f<3;f++){ax[f].r=0;ax[f].off=unsigned((qs[f]*G)>>(32+e-k));}
    Law law(k,e);Shape n{B,B,B};auto l=histogram(n,ax,law,e,false),h=histogram(n,ax,law,e,true);
    auto z=joinCounts(l,h,mask,B);
    if(argc==6){
        std::ofstream out(argv[5],std::ios::binary);out.write(reinterpret_cast<const char*>(mask.data()),mask.size()*sizeof(U));
        if(!out)throw std::runtime_error("write torus table");
    }
    // Compare every lookup on a planted full word against a direct scalar mixer.
    Model model(64);U seed=827541;
    for(int sample=0;sample<32768;sample++){
        U u=randword(seed),yl=model.y(model.f(u)),yh=model.y(model.f(u+G)),topBits=~0ull<<(64-k);
        auto digit=[&](U y,int shift){return unsigned(y>>(64-k-shift));};
        unsigned gL=((digit(yl,27)^digit(yl,54))>>(k-3))&7,gH=((digit(yh,27)^digit(yh,54))>>(k-3))&7;
        unsigned key=0;
        for(int f=0;f<3;f++){
            auto value=[&](U y){
                unsigned scalar=(I1*(y&~(topBits|(topBits>>27)|(topBits>>54))))>>(32+e-k);
                unsigned correction=unsigned(qs[f]*I1)*digit(y,0)+ax[f].b*digit(y,27)+ax[f].c*digit(y,54);
                return qs[f]*scalar+(correction<<(32-e));
            };
            int shift=32-std::countr_zero(unsigned(B));
            key=key*B+(((unsigned(value(yh)-ax[f].off)>>shift)-(value(yl)>>shift))&(B-1));
        }
        if(!(mask[key]>>(gL*8+gH)&1))throw std::runtime_error("lost torus planting");
    }
    std::cout<<k<<','<<e<<','<<B<<','<<splits<<','<<number(z[0])<<','<<number(z[1])<<','<<number(z[0]*64)<<','<<number(z[2])<<','<<number(z[3])<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
