#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <iostream>
#include <vector>
using U=uint64_t;
constexpr U K=0x94d049bb133111ebULL;
struct Solve {
    int n=0,s=0,k=0,overlap=-1,boundary=0;
    U d=0,t=0,mask=0,low=0,inv=1;
    std::vector<U> rows,kernel,answers,visits,children;
    U allowed=0,compatible=0,tested=0,solution_count=0;
    bool stream=false;
    int next[64][16][4]={};
    U sol[64]={},bas[64]={},map[8][256]={},decode[8][256]={},bad[8][256]={};
    U linear(U x)const{
        U z=0;
        for(int i=0;i<(n+7)/8;i++)z^=map[i][(x>>(8*i))&255];
        return z;
    }
    U unmix(U x)const{
        U w=x*inv&mask,z=w;
        for(int i=s;i<n;i+=s)z^=w>>i;
        return z;
    }
    void prepare(){
        mask=n==64?~U(0):(U(1)<<n)-1;low=(U(1)<<k)-1;
        for(int j=0;j<6;j++)inv*=2-K*inv;
        for(int j=0;j<n;j++){
            U col=0;
            for(int i=0;i<n;i++)col|=((rows[i]>>j)&1)<<i;
            for(int a=0;a<256;a++)if((a>>(j%8))&1)map[j/8][a]^=col;
            if(j<k)continue;
            U b=col&low,x=U(1)<<j;
            while(b){
                int p=63-std::countl_zero(b);
                if(!bas[p]){bas[p]=b;sol[p]=x;break;}
                b^=bas[p];x^=sol[p];
            }
            if(!b)kernel.push_back(x);
        }
        for(int j=0;j<(k+7)/8;j++)for(int a=0;a<256;a++){
            U b=(U(a)<<(8*j))&low,x=0;
            for(int i=k-1;i>=0;i--)if((b>>i)&1){b^=bas[i];x^=sol[i];}
            decode[j][a]=x;bad[j][a]=b;
        }
    }
    void transitions(int fixed,int carry){
        overlap=fixed;boundary=carry;
        for(auto &layer:next)for(auto &state:layer)for(auto &v:state)v=0;
        for(int i=0;i<k;i++)for(int state=1;state<16;state++){
            int dl=(d>>i)&1,dh=(d>>(i+s))&1;
            for(int c=0;c<4;c++)if(state>>c&1)for(int a=0;a<2;a++)for(int b=0;b<2;b++){
                int l=a+dl+(c&1),h=b+dh+(c>>1);
                if(overlap>=0){
                    if(i<k-s && b!=(overlap>>i&1))continue;
                    if(i>=s && a!=(overlap>>(i-s)&1))continue;
                    if(i==s-1 && (l>>1)!=boundary)continue;
                }
                int code=(a^b)+2*((l^h)&1);
                int outgoing=(l>>1)+2*(h>>1);
                next[i][state][code]|=1<<outgoing;
            }
        }
    }
    void leaf(U wl,U wh){
        allowed++;
        U xl=K*wl&low,xh=K*wh&low,r=(xl^t^linear(xh))&low,b=0;
        for(int j=0;j<(k+7)/8;j++){
            int a=(r>>(8*j))&255;
            xh^=decode[j][a];b^=bad[j][a];
        }
        if(b)return;
        compatible++;
        U x=xh;
        for(U i=0;i<(U(1)<<kernel.size());i++){
            if(i)x^=kernel[std::countr_zero(i)];
            U y=unmix(linear(x)^t);
            if(((unmix(x)-y)&mask)==d){
                U limb=(U(1)<<s)-1;
                if(overlap<0 || (((y>>s)&((U(1)<<(k-s))-1))==U(overlap) &&
                    (((y&limb)+(d&limb))>>s)==U(boundary))){
                    solution_count++;
                    if(stream)std::cout<<"{\"y\":"<<y<<"}\n";else answers.push_back(y);
                }
            }
            tested++;
        }
    }
    void visit(int depth,int state,U wl,U wh){
        visits[depth]++;
        if(depth==k){leaf(wl,wh);return;}
        for(int c=0;c<4;c++)if(next[depth][state][c]){
            children[depth]++;
            visit(depth+1,next[depth][state][c],wl|(U(c&1)<<depth),wh|(U(c>>1)<<depth));
        }
    }
};
int main(int argc,char**argv){
    Solve p;std::cin>>p.n>>p.s>>p.k>>p.d>>p.t;
    p.rows.resize(p.n);for(auto &r:p.rows)std::cin>>r;
    p.prepare();p.visits.resize(p.k+1);p.children.resize(p.k);
    auto start=std::chrono::steady_clock::now();
    bool physical=false;
    for(int i=1;i<argc;i++){
        std::string_view arg(argv[i]);if(arg=="physical")physical=true;else if(arg=="--stream")p.stream=true;else return 2;
    }
    if(!physical){
        p.transitions(-1,0);p.visit(0,5,0,0);
    }else{
        for(int fix=0;fix<(1<<(p.k-p.s));fix++)for(int c=0;c<2;c++){
            p.transitions(fix,c);p.visit(0,1<<(2*c),0,0);
        }
    }
    double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    auto arr=[](const auto &a){std::cout<<"[";bool first=true;for(auto x:a){if(!first)std::cout<<",";first=false;std::cout<<x;}std::cout<<"]";};
    std::cout<<"{\"n\":"<<p.n<<",\"cut\":"<<p.k<<",\"kernel\":"<<p.kernel.size()<<",\"tree_levels\":";arr(p.visits);
    std::cout<<",\"allowed\":"<<p.allowed<<",\"compatible\":"<<p.compatible<<",\"verified\":"<<p.tested<<",\"solutions\":";arr(p.answers);
    std::cout<<",\"solution_count\":"<<p.solution_count<<",\"streamed\":"<<(p.stream?"true":"false")<<",\"seconds\":"<<elapsed<<"}\n";
}

