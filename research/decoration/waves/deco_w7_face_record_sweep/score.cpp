#define main wave5_cli
#include "../deco_w5_world_record_diamonds/score.cpp"
#undef main

constexpr U d0=7641999375205503142ULL;
struct FloorGrid: Grid {
    int ox,oz;U floorA,floorB;bool withFloor;
    void setFloor(U w,int cx,int cz){
        Raw world(w),floor(0);
        floor.a=world.next()^0xbbf7928b7bf1d285ULL;
        floor.b=world.next()^0xc4dc7cf90e1b3b94ULL;
        floorA=floor.next();floorB=floor.next();ox=cx*16;oz=cz*16;
    }
    bool bedrock(Pos p)const{
        if(p.y>=-59)return false;
        U q=U(int32_t(uint32_t(ox+p.x)*3129871u))^(U(oz+p.z)*116129781ULL)^U(p.y);
        U hash=U(int64_t(q*q*42317861+q*11)>>16);
        U a=floorA^hash;
        U bits=(Raw::rot(a+floorB,17)+a)>>40;
        return bits*5<U(-59-p.y)*(1<<24);
    }
    std::pair<bool,bool> substrate(Pos p){return {!value[key(p)] && (!withFloor || !bedrock(p)),false};}
};
thread_local FloorGrid grid;
std::vector<int> core;
struct Peaks {int faces=0,all=0,mixed=0;};
template<bool faceOnly> void measureCore(FloorGrid& env,Peaks& peaks){
    static const auto moves=[](){
        std::vector<int> offsets;
        for(int x=-1;x<=1;x++)for(int y=-1;y<=1;y++)for(int z=-1;z<=1;z++){
            int n=abs(x)+abs(y)+abs(z);
            if(n && (!faceOnly || n==1))offsets.push_back(x+y*plane+z*side);
        }return offsets;
    }();
    auto visit=[&](bool pure){
        for(int k:core){
            auto allowed=[&](int v){return v && v!=255 && (!pure || v%8!=1);};
            if(env.seen[k] || !allowed(env.value[k]))continue;
            env.queue.clear();env.queue.push_back(k);env.seen[k]=1;bool fossil=false,central=false;
            for(size_t j=0;j<env.queue.size();j++){
                int i=env.queue[j],v=env.value[i];fossil|=v%8==1;central|=v<8 && v!=1;
                for(int step:moves){int q=i+step;if(!env.seen[q] && allowed(env.value[q])){env.seen[q]=1;env.queue.push_back(q);}}
            }
            if(!central)continue;
            if(pure){int &v=faceOnly?peaks.faces:peaks.all;v=std::max(v,int(env.queue.size()));}
            else if(fossil)peaks.mixed=std::max(peaks.mixed,int(env.queue.size()));
        }
        for(int i:env.points)env.seen[i]=0;
    };
    visit(true);
    if constexpr(!faceOnly)if(std::any_of(env.points.begin(),env.points.end(),[&](int k){return env.value[k]%8==1;}))visit(false);
}
struct Row{int64_t world;int cx,cz,track;};
std::string evaluate(Row h){
    constexpr int dx[]={0,-1,0,-1,1,0,1,-1,1},dz[]={0,0,-1,-1,0,1,-1,1,1};
    Raw r(h.world);U a=r.odd(),b=r.odd(),d[9];bool fossilOK[9]{};
    for(int c=0;c<9;c++){
        d[c]=U(h.world)^(16*(a*U(h.cx+dx[c])+b*U(h.cz+dz[c])));
        Raw f(d[c]+salt(1));if(gate(f,1)){auto p=position(f,1);fossilOK[c]=fossil_biome(h.world,16*(h.cx+dx[c])+p.x,p.y,16*(h.cz+dz[c])+p.z);}
    }
    if(d[0]!=d0)abort();
    auto& env=grid;env.setFloor(h.world,h.cx,h.cz);
    auto place=[&](int c,int id){
        if(id==1 && !fossilOK[c])return;
        env.writer=c;Raw rng(d[c]+salt(id));simulate(env,rng,id,dx[c]*16,dz[c]*16);
    };
    Peaks solid,rock;
    for(int pass=0;pass<3;pass++){
        env.reset();env.withFloor=pass!=0;
        if(pass<2)for(int id:{1,18,19,20,21})for(int c=0;c<9;c++)place(c,id);
        else for(int c:{3,1,7,2,0,5,6,4,8})for(int id:{1,18,19,20,21})place(c,id);
        Peaks& p=pass?rock:solid;measureCore<true>(env,p);measureCore<false>(env,p);
    }
    char line[220];
    snprintf(line,sizeof(line),"%ld\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n",h.world,h.cx,h.cz,h.track,solid.faces,solid.all,solid.mixed,rock.faces,rock.all,rock.mixed);
    return line;
}
int main(int argc,char**argv){
    loadShapes();
    if(argc==2 && std::string(argv[1])=="--dump"){
        for(int id:{18,19,20,21}){Raw rng(d0+salt(id));simulate(grid,rng,id,0,0);}
        for(int k:grid.points){auto p=unpack(k);printf("%d %d %d %d\n",p.x,p.y,p.z,grid.value[k]+16);}
        return 0;
    }
    if(argc==2 && std::string(argv[1])=="--floor"){
        int64_t w;int x,y,z;
        while(scanf("%ld%d%d%d",&w,&x,&y,&z)==4){
            grid.setFloor(w,0,0);puts(grid.bedrock({x,y,z})?"1":"0");
        }
        return ferror(stdin)||ferror(stdout);
    }
    if(argc!=1)return 2;
    std::ifstream f("results/core.tsv");std::string header;getline(f,header);
    int x,y,z,id;while(f>>x>>y>>z>>id)core.push_back(key({x,y,z}));if(core.size()!=55)return 2;
    puts("world\tcx\tcz\ttrack\tsolid6\tsolid26\tsolidMixed\tfloor6\tfloor26\tfloorMixed");
    for(;;){
        Row rows[512];int n=0;
        while(n<512 && scanf("%ld%d%d%d",&rows[n].world,&rows[n].cx,&rows[n].cz,&rows[n].track)==4)++n;
        if(!n)break;
        std::vector<std::string> output(n);
        #pragma omp parallel for schedule(static)
        for(int j=0;j<n;j++)output[j]=evaluate(rows[j]);
        for(auto& line:output)fputs(line.c_str(),stdout);
    }
    return ferror(stdin)||ferror(stdout);
}
