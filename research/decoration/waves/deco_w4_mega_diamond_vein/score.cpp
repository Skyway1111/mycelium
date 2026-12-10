#include "simulator.hpp"
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <omp.h>
#include <tuple>
using Clock=std::chrono::steady_clock;
constexpr int width=64,height=128;
int key(Pos p){return (p.z+16)*width*height+(p.y+64)*width+p.x+16;}
Pos unkey(int k){return {k%width-16,(k/width)%height-64,k/(width*height)-16};}
struct Best {int size=0,fossils=0,mask=0,chunks=0,origins=0,dist=9999;Pos anchor{};};
struct Grid {
    static constexpr bool audit=false;
    unsigned char blocks[width*width*height]{},marked[width*width*height]{};
    int chunk=0;
    std::vector<int> points,queue;
    void reset(){
        for(int k:points){blocks[k]=0;marked[k]=0;}
        points.clear();queue.clear();
    }
    bool admit(Pos){return true;}
    bool geometry(){return true;}
    bool fossilAllowed(){return true;}
    void set(Pos p,int val){int k=key(p);if(!blocks[k])points.push_back(k);blocks[k]=val;}
    void bone(Pos p){set(p,255);}
    std::pair<bool,bool> substrate(Pos p){return {!blocks[key(p)],false};}
    void write(Pos p,int id){set(p,(id==1?1:id-16)+chunk*8);}
    std::array<Best,8> components(bool multi,bool faces){
        std::array<Best,8> out{};
        static constexpr auto steps=[](){std::array<int,26>a{};int n=0;
            for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++)
                if(x||y||z)a[n++]=x+y*width+z*width*height;
            return a;}();
        for(int k:points){
            if(blocks[k]==255||marked[k])continue;
            queue.clear();queue.push_back(k);marked[k]=1;
            Best b;b.anchor=unkey(k);
            unsigned sources=0;unsigned long long physical=0;
            for(size_t i=0;i<queue.size();i++){
                int j=queue[i],val=blocks[j];Pos p=unkey(j);
                b.fossils+=(val&7)==1;
                b.mask|=1<<((val&7)-1);sources|=1<<(val/8);
                physical|=1ULL<<((p.x/16+(p.x<0?0:1))+5*((p.z<0?0:1)+p.z/16));
                b.dist=std::min(b.dist,std::max(abs(p.x-15),abs(p.z-15)));
                for(int step:steps){
                    if(faces && abs(step)!=1 && abs(step)!=width && abs(step)!=width*height)continue;
                    int t=j+step;
                    // y=-64 wraps to the unused top row of the previous z plane.
                    if(blocks[t] && blocks[t]!=255 && !marked[t]){queue.push_back(t);marked[t]=1;}
                }
            }
            b.size=queue.size();b.chunks=std::popcount(physical);b.origins=std::popcount(sources);
            if(multi && (!(sources&1) || b.origins<2 || b.chunks<2))continue;
            bool f=b.mask&1;if(!(b.mask&30))continue;
            auto keep=[&](int j){if(b.size>out[j].size)out[j]=b;};
            keep(f);if(b.dist<=2)keep(2+f);
            if((b.mask&30)==30)keep(4+f);
            if(b.fossils>=5 && f)keep(7);
        }
        return out;
    }
};
thread_local Grid grid;
struct World{int64_t d,w;int x,z;};
void score(World w,bool multi,bool faces,int minSize,std::string& out){
    Raw wr(U(w.w));U a=wr.odd(),b=wr.odd();
    U ds[4];int n=multi?4:1;
    for(int c=0;c<n;c++)ds[c]=(U(w.w)^(16*(U(w.x+(c&1))*a+U(w.z+(c>>1))*b)));
    if(ds[0]!=U(w.d))std::abort();
    bool hasFossil=false;for(int c=0;c<n;c++){Raw r(ds[c]+salt(1));hasFossil|=gate(r,1);}
    const char* names[]={"pure","mixed","corner","fcorner","four","fourMixed","unused","richMixed"};
    for(int fossil=0;fossil<=int(hasFossil);fossil++){
        grid.reset();
        for(int id:{1,18,19,20,21}){
            if(id==1 && !fossil)continue;
            for(int c=0;c<n;c++){
                Raw r(ds[c]+salt(id));grid.chunk=c;
                simulate(grid,r,id,16*(c&1),16*(c>>1));
            }
        }
        auto ranked=grid.components(multi,faces);
        for(int j=0;j<8;j++){
            if(j==6 || (j&1)!=fossil || (multi && (j==2||j==3)))continue;
            auto v=ranked[j];int cutoff=(j==2||j==3)?std::min(minSize,16):minSize;
            if(v.size<cutoff)continue;
            char line[256];int len=snprintf(line,sizeof(line),"%s\t%d\t%lld\t%lld\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n",
                names[j],v.size,(long long)w.d,(long long)w.w,w.x,w.z,v.anchor.x,v.anchor.y,v.anchor.z,v.mask,v.chunks,v.origins);
            out.append(line,len);
        }
    }
}
int main(int argc,char**argv){
    if(argc<3 || argc>4){fprintf(stderr,"usage: score seeds|worlds MIN_SIZE\n");return 2;}
    bool multi=!strcmp(argv[1],"worlds"),faces=argc==4 && !strcmp(argv[3],"faces");int minSize=atoi(argv[2]);
    loadShapes();size_t total=0;auto t=Clock::now();
    std::vector<World> batch(4096);std::vector<std::string> lines(batch.size());std::vector<int64_t> seeds(batch.size());
    for(;;){
        int n=0;
        if(!multi){n=fread(seeds.data(),8,seeds.size(),stdin);for(int i=0;i<n;i++)batch[i]={seeds[i],seeds[i],0,0};}
        else while(n<int(batch.size())){long long d,w;int x,z;if(scanf("%lld%lld%d%d",&d,&w,&x,&z)!=4)break;batch[n++]={d,w,x,z};}
        if(!n)break;
        #pragma omp parallel for schedule(static)
        for(int i=0;i<n;i++){lines[i].clear();score(batch[i],multi,faces,minSize,lines[i]);}
        for(int i=0;i<n;i++)fwrite(lines[i].data(),1,lines[i].size(),stdout);
        total+=n;
    }
    fprintf(stderr,"worlds=%zu seconds=%.3f\n",total,std::chrono::duration<double>(Clock::now()-t).count());
}
