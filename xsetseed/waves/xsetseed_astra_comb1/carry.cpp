#include "common.hpp"
using Big=unsigned __int128;
std::string dec(Big u){if(!u)return "0";std::string s;while(u){s.push_back('0'+u%10);u/=10;}std::reverse(s.begin(),s.end());return s;}
struct Lane{U raw,y,x,carry1,carry2;};
struct State{Lane low,high;unsigned plus;};
struct Joint{
    Mix f;Matrix B;int boundary;std::string path;std::vector<int> left{0},right{0};std::vector<U> check{0};
    std::vector<Big> visits,accepted;std::vector<U> answers;
    Joint(int n,const char* file,std::string p):f(n),B(f,file),boundary(std::min(n,f.a+f.b)),path(p){
        for(char c:path){
            left.push_back(left.back()+(c!='H'));right.push_back(right.back()+(c!='L'));
            check.push_back(B.ready[left.back()]&mask(right.back()));
        }
        assert(left.back()==n && right.back()==n);
        visits.resize(check.size());accepted.resize(check.size());
    }
    Lane initial(U raw)const{
        U v=(raw^(raw>>f.a))&mask(f.b);Big prod=Big(K1)*v;
        return {raw,U(prod)&mask(f.b),0,U(prod>>f.b),0};
    }
    static unsigned mulbit(U k,unsigned bit,U& carry){
        Big total=Big(carry)+(bit?k:0);carry=U(total>>1);return unsigned(total&1);
    }
    void advance(Lane& z,int i)const{
        int j=f.b+i;unsigned upper=0;
        if(j<f.n){
            unsigned v=((z.raw>>j)^((j+f.a<f.n)?(z.raw>>(j+f.a)):0))&1;
            upper=mulbit(K1,v,z.carry1);z.y|=U(upper)<<j;
        }
        unsigned w=((z.y>>i)&1)^upper;
        z.x|=U(mulbit(K2,w,z.carry2))<<i;
    }
    void dfs(const State& s,int depth){
        visits[depth]++;
        if(depth && check[depth]!=check[depth-1] &&
           (B.fail(s.low.x,s.high.x)&(check[depth]^check[depth-1])))return;
        accepted[depth]++;
        if(depth+1==int(check.size())){
            assert(f.x(s.low.raw)==s.low.x && f.x(s.low.raw+G)==s.high.x && !B.fail(s.low.x,s.high.x));
            answers.push_back(s.low.raw);return;
        }
        int t=std::max(left[depth],right[depth]);
        if(std::max(left[depth+1],right[depth+1])==t){dfs(s,depth+1);return;}
        int j=f.a+f.b+t;
        for(int bit=0;bit<(j<f.n?2:1);bit++){
            State next=s;
            if(j<f.n){
                unsigned sum=bit+((G>>j)&1)+s.plus;
                next.low.raw|=U(bit)<<j;next.high.raw|=U(sum&1)<<j;next.plus=sum>>1;
            }
            advance(next.low,t);advance(next.high,t);dfs(next,depth+1);
        }
    }
    void run(U start,U end){
        auto begin=Clock::now();
        for(U raw=start;raw<end;raw++){
            Big sum=Big(raw)+(G&mask(boundary));
            State s{initial(raw),initial(U(sum)&mask(boundary)),unsigned(sum>>boundary)};dfs(s,0);
        }
        std::sort(answers.begin(),answers.end());
        std::cout<<"# elapsed "<<seconds(begin)<<" seeds";for(auto u:answers)std::cout<<' '<<u;std::cout<<'\n';
        std::cout<<"l,h,visited,survive\n";
        for(size_t i=0;i<check.size();i++)std::cout<<left[i]<<','<<right[i]<<','<<dec(visits[i])<<','<<dec(accepted[i])<<'\n';
    }
};
int main(int argc,char**argv){
    assert(argc>=3);int n=std::stoi(argv[1]);Joint c(n,argv[2],argc>3?argv[3]:std::string(n,'D'));
    U start=argc>4?std::stoull(argv[4],nullptr,0):0,end=argc>5?std::stoull(argv[5],nullptr,0):U(1)<<c.boundary;
    assert(start<=end && end<=(U(1)<<c.boundary));c.run(start,end);
}

