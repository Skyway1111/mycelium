#include "../xsetseed_astra_comb1/common.hpp"
#include <immintrin.h>
struct Linear {
    std::array<std::array<U,256>,8> table{};
    void add_row(int i,U row){
        for(int j=0;j<8;j++)for(int x=0;x<256;x++)
            table[j][x]|=U(std::popcount(row&(U(x)<<(8*j)))&1)<<i;
    }
    U operator()(U x) const {U s=0;for(const auto &t:table){s^=t[x&255];x>>=8;}return s;}
};
struct Solver {
    Mix f;int h,r,e;U free,target;Linear L,H;
    std::vector<U> flips;std::vector<U> outputs;
    U count=0;unsigned max_dimension=0;
    Solver(int n,int h,U t,U free):f(n),h(h),r(n-h),e(r-f.b),free(free&f.m),target(t){
        assert(h>=1 && h<=std::min(f.a,f.b) && e>0);
        for(int j=0;j<h;j++)flips.push_back(undo(U(1)<<(r+j),f.a));
    }
    struct Context{U c,d,C,low;};
    Context context(U v) const {
        U y=K1*(v&mask(r))&f.m,yl=y&mask(r),d=(yl>>e)&mask(h);
        U base=K2*((yl^(yl>>f.b))^(d<<e))&f.m;
        return {y>>r,d,base>>e,base&mask(e)};
    }
    U upper(const Context &p,U q)const{
        U Y=(K1*q+p.c)&mask(h);
        return ((p.C+K2*((p.d^Y)+(Y<<f.b)))<<e)&f.m;
    }
    void leaf(U fixed,U occupied){
        U active=0;
        for(int i=0;i<h;i++)if((free&flips[i])==flips[i] && !(flips[i]&occupied))active|=U(1)<<i;
        max_dimension=std::max(max_dimension,unsigned(std::popcount(active)));
        U floating=free&~occupied&~(active<<r),sub=0;
        do{
            U u=fixed|sub,rawh=(u+G)&f.m,vl=u^(u>>f.a),vh=rawh^(rawh>>f.a);
            auto l=context(vl),hh=context(vh);U needed=target^L(l.low)^H(hh.low);
            count++;U diff=0;
            do{
                if((L(upper(l,(vl>>r)^diff))^H(upper(hh,(vh>>r)^diff)))==needed){
                    U answer=u;for(U d=diff;d;d&=d-1)answer^=flips[std::countr_zero(d)];
                    outputs.push_back(answer);
                }
                diff=(diff-active)&active;
            }while(diff);
            sub=(sub-floating)&floating;
        }while(sub);
    }
    void path(int i,int carry,U fixed,U occupied){
        while(i<f.n-1){
            int g=G>>i&1;U b=U(1)<<i;
            if(g!=carry){
                if(free&b){path(i+1,0,fixed,occupied|b);fixed|=b;occupied|=b;carry=1;}
                else carry=(fixed>>i)&1;
            }i++;
        }
        leaf(fixed,occupied);
    }
};
int main(int argc,char**argv){
    if(argc<5){std::cerr<<"group_solve n h target_hex matrix_file [free_mask_hex base_hex [verify]]\n";return 2;}
    int n=std::stoi(argv[1]),h=std::stoi(argv[2]);U free=argc>5?std::stoull(argv[5],nullptr,16):mask(n);
    U base=argc>6?std::stoull(argv[6],nullptr,16)&mask(n)&~free:0;
    Solver s(n,h,std::stoull(argv[3],nullptr,16),free);std::ifstream in(argv[4]);
    for(int i=0;i<n;i++){U l,hh;in>>std::hex>>l>>hh;assert(in);s.L.add_row(i,l);s.H.add_row(i,hh);}
    auto st=Clock::now();s.path(0,0,base,0);auto t=seconds(st);
    std::sort(s.outputs.begin(),s.outputs.end());
    if(argc>7){
        assert(std::popcount(s.free)<=28);std::vector<U> brute;U z=0;
        do{U u=base|z;if((s.L(s.f.x(u))^s.H(s.f.x(u+G)))==s.target)brute.push_back(u);z=(z-s.free)&s.free;}while(z);
        assert(brute==s.outputs);
    }
    std::cout<<"groups "<<s.count<<" max_dimension "<<s.max_dimension<<" seconds "<<t<<" solutions";
    for(U u:s.outputs)std::cout<<' '<<std::hex<<u;std::cout<<'\n';
}
