#include "../deco_w4_mega_diamond_vein/simulator.hpp"
#include <cstdio>
#include <cstring>
#include <omp.h>
extern "C" int fossil_biome(long long,int,int,int);

constexpr int side=64, plane=side*side;
int key(Pos p){return (p.y+65)*plane+(p.z+24)*side+p.x+24;}
Pos unpack(int k){return {k%side-24,k/plane-65,(k/side)%side-24};}
struct Grid {
    static constexpr bool audit=false;
    unsigned char value[90*plane]{},seen[90*plane]{};
    std::vector<int> points,queue;
    int writer=0,attempt=0,feature=0;
    bool explain=false,edge=false;
    Pos origin{};
    void reset(){
        for(int k:points){value[k]=seen[k]=0;}
        points.clear();
    }
    bool geometry(){return true;}
    bool fossilAllowed(){return true;}
    bool admit(Pos p){
        origin=p;++attempt;
        if(explain)printf("origin\t%d\t%d\t%d\t%d\t%d\n",feature,attempt,p.x,p.y,p.z);
        return true;
    }
    void put(Pos p,int v){int k=key(p);if(!value[k])points.push_back(k);value[k]=v;}
    void bone(Pos p){put(p,255);}
    std::pair<bool,bool> substrate(Pos p){return {!value[key(p)],false};}
    void write(Pos p,int id){
        put(p,writer*8+(id==1?1:id-16));
        if(explain)printf("block\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n",id,attempt,origin.x,origin.y,origin.z,p.x,p.y,p.z);
    }
    struct Component{
        int size=0, fossil=0, writers=0;
        Pos lo{99,99,99},hi{-99,-99,-99};
        void add(int k,int v){
            auto p=unpack(k);size++;fossil+=(v%8==1);writers|=1<<(v/8);
            lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
            hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
        }
    };
    template<bool face> Component best(bool central,bool mixed){
        static const auto steps=[](){std::vector<int> s;
            for(int y=-1;y<=1;y++)for(int z=-1;z<=1;z++)for(int x=-1;x<=1;x++){
                int d=abs(x)+abs(y)+abs(z);if(d && (!face || d==1))s.push_back(y*plane+z*side+x);
            }return s;}();
        Component result;
        for(int k:points){
            if(seen[k] || value[k]==255)continue;
            // Visit only components touching the target corner.
            auto p=unpack(k);if(p.x < -5 || p.z < -5 || p.x>(edge?20:5) || p.z>(edge?20:5))continue;
            queue.clear();queue.push_back(k);seen[k]=1;Component c;
            for(size_t i=0;i<queue.size();i++){
                int j=queue[i];c.add(j,value[j]);
                for(int d:steps){int n=j+d;if(value[n] && value[n]!=255 && !seen[n]){
                    seen[n]=1;queue.push_back(n);
                }}
            }
            if(c.size>result.size && bool(c.fossil)==mixed && c.fossil<c.size && (!central || (c.writers&1)))result=c;
        }
        for(int k:points)seen[k]=0;
        return result;
    }
};
thread_local Grid g;
struct World{int64_t d,w;int x,z;};
void score(World w,bool multi,bool detail,bool edge,bool ensemble,std::string& out){
    Raw wr{U(w.w)};U a=wr.odd(),b=wr.odd();
    U ds[9];int dx[]={0,-1,0,-1,1,0,1,-1,1},dz[]={0,0,-1,-1,0,1,-1,1,1};
    int n=multi?9:1;
    for(int i=0;i<n;i++)ds[i]=U(w.w)^(16*(U(w.x+dx[i])*a+U(w.z+dz[i])*b));
    if(ds[0]!=U(w.d))std::abort();
    bool fossilAt[9]{},hasFossil=false;
    for(int c=0;multi && c<n;c++){
        Raw r(ds[c]+salt(1));if(!gate(r,1))continue;
        auto p=position(r,1);
        fossilAt[c]=fossil_biome(w.w,(w.x+dx[c])*16+p.x,p.y,(w.z+dz[c])*16+p.z);
        hasFossil|=fossilAt[c];
    }
    g.explain=detail;g.edge=edge;
    bool enableFossil=true;
    auto place=[&](int id,int c){
        if(id==1 && (!enableFossil || !fossilAt[c]))return;
        Raw r(ds[c]+salt(id));g.writer=c;g.attempt=0;g.feature=id;simulate(g,r,id,16*dx[c],16*dz[c]);
    };
    Grid::Component all,face,mix;
    const int writers[]={3,1,2,0,7,5,6,4,8};
    int orders=1+int(ensemble && multi),passes=1+int(ensemble && hasFossil);
    for(int pass=0;pass<passes*orders;pass++){
        int order=pass%orders;enableFossil=pass<orders;
        g.reset();
        if(order){
            for(int c:writers)for(int id:{1,18,19,20,21})place(id,c);
        }else{
            for(int id:{1,18,19,20,21})for(int c=0;c<n;c++)place(id,c);
        }
        if(!multi && !detail){
            int count=0;for(int k:g.points){auto p=unpack(k);count+=(p.x<=13 && p.z<=13);}
            if(count<44)return;
        }
        auto comp=g.best<false>(true,false);
        if(!multi && !detail && comp.size<44)return;
        if(comp.size>all.size)all=comp;
        comp=g.best<true>(true,false);if(comp.size>face.size)face=comp;
        if(hasFossil && enableFossil){comp=g.best<false>(true,true);if(comp.size>mix.size)mix=comp;}
    }
    if(!multi && !detail && all.size<46 && face.size<40)return;
    char line[256];
    snprintf(line,sizeof(line),"%lld\t%lld\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n",
        (long long)w.d,(long long)w.w,w.x,w.z,all.size,face.size,mix.size,mix.fossil,all.lo.x,all.lo.y,all.lo.z,all.hi.x,all.hi.y,all.hi.z);
    out+=line;
}
int main(int argc,char**argv){
    if(argc!=2)return 2;
    bool edge=!strcmp(argv[1],"edge");
    bool classic=!strcmp(argv[1],"classic");
    bool multi=classic || edge || !strcmp(argv[1],"worlds"),detail=!strcmp(argv[1],"explain");
    loadShapes();
    printf("decoration\tworld\tcx\tcz\tpure26\tpure6\tmixed26\tfossil\tminX\tminY\tminZ\tmaxX\tmaxY\tmaxZ\n");
    for(;;){
        World batch[2048];int n=0;
        if(!multi && !detail){int64_t d[2048];n=fread(d,8,2048,stdin);for(int i=0;i<n;i++)batch[i]={d[i],d[i],0,0};}
        else while(n<2048){World w;int k=scanf("%ld",&w.d);if(k!=1)break;
            if(multi){if(scanf("%ld%d%d",&w.w,&w.x,&w.z)!=3)return 2;}
            else {w.w=w.d;w.x=w.z=0;}batch[n++]=w;
        }
        if(!n)break;
        std::string lines[2048];
        #pragma omp parallel for schedule(static) if(!detail)
        for(int i=0;i<n;i++)score(batch[i],multi,detail,edge,!classic,lines[i]);
        for(int i=0;i<n;i++)fputs(lines[i].c_str(),stdout);
    }
}
