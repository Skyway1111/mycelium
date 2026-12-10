#include "common.hpp"
#include <string>
U rotate_word(U x,int r,int n){return ((x<<r)&low(n))|(x>>(n-r));}
void check(int n,int r){
    Mix m(n);
    auto rot=[&](U x){return rotate_word(x,r,n);};
    std::array<U,64> vectors{},labels{};
    std::vector<U> kernel;
    for(int j=0;j<n;++j){
        U label=U(1)<<j,x=m.v(rot(label))^rot(m.v(label));
        while(x){
            int t=63-std::countl_zero(x);
            if(!vectors[t]){vectors[t]=x;labels[t]=label;break;}
            x^=vectors[t];label^=labels[t];
        }
        if(!x)kernel.push_back(label);
    }
    assert(kernel.size()<=34);
    for(U u:kernel) assert(rot(m.v(u))==m.v(rot(u)));
    U size=U(1)<<kernel.size(),pass1=0,pass2=0,pass3=0;
    // v is linear, so enumerate directly in its image of the kernel.
    for(U& u:kernel)u=m.v(u);
    U v=0;
    for(U t=0;t<size;++t){
        U y=v*K1&m.mask, yy=rot(v)*K1&m.mask;
        if(yy==rot(y)){
            ++pass1;
            U w=y^(y>>m.b),ww=yy^(yy>>m.b);
            if(rot(w)==ww){
                ++pass2;
                pass3+=(ww*K2&m.mask)==rot(w*K2&m.mask);
            }
        }
        if(t+1<size)v^=kernel[std::countr_zero(t+1)];
    }
    std::cout<<"rotkernel "<<n<<" "<<r<<" "<<size<<" "<<pass1<<" "<<pass2<<" "<<pass3<<std::endl;
}
void periodic(int n) {
    Mix m(n);int section=std::min(n,32);
    for(int p=1;p<=n/2;++p)if(n%p==0){
        U repeats=m.mask/low(p),size=U(1)<<p;
        for(U shift : {U(0),G&m.mask}){
            U count=0,base=m.f(shift);
            for(U x=0;x<size;++x){
                U z=m.f((x*repeats)^shift)^base;
                count+=z==rotate_word(z,p,n);
            }
            std::cout<<"periodic "<<n<<" "<<p<<" "<<(shift!=0)<<" "<<count<<std::endl;
        }
    }
    // For the native full-domain RX relation, measure a specified raw section.
    if(n==64)section=22;
    U start=n==64?0x9bd79fc4a8400000ULL:0, hits=0;
    for(U x=0;x<(U(1)<<section);++x){
        U u=start|x;
        hits+=m.f(rotate_word(u,n/2,n)^1)==(rotate_word(m.f(u),n/2,n)^m.f(1));
    }
    std::cout<<"rx "<<n<<" "<<section<<" "<<std::hex<<start<<std::dec<<" "<<hits<<std::endl;
}
int main(int argc,char**argv){
    if(argc<3)return 2;
    if(std::string(argv[1])=="periodic"){
        for(int i=2;i<argc;++i)periodic(std::stoi(argv[i]));
    }else{
        int n=std::stoi(argv[1]);for(int r=std::stoi(argv[2]);r<=n/2;++r)check(n,r);
    }
}
