#define main previous_cli
#include "../deco_w5_world_record_diamonds/score.cpp"
#undef main

int main(int argc,char**argv){
    if((argc!=2 && argc!=3) || (std::string(argv[1])!="pure" && std::string(argv[1])!="fossil"))return 2;
    bool mixed=std::string(argv[1])=="fossil";
    bool dump=argc==3 && std::string(argv[2])=="blocks";
    if(argc==3 && !dump)return 2;
    loadShapes();
    if(!dump)printf("decoration\tmode\tanchorRegion\tlargeX\tlargeY\tlargeZ\tsize26\tfossil26\tbest6\tminX\tminY\tminZ\tmaxX\tmaxY\tmaxZ\n");
    U seeds[8192];
    while(size_t n=fread(seeds,8,8192,stdin)){
        std::vector<std::string> rows(n);
        #pragma omp parallel for schedule(static)
        for(size_t i=0;i<n;i++){
            U d=seeds[i];g.reset();g.writer=0;g.edge=true;
            for(int id:{1,18,19,20,21}){
                if(id==1 && !mixed)continue;
                Raw r(d+salt(id));simulate(g,r,id,0,0);
            }
            if(dump){
                char line[100];
                for(int k:g.points){
                    auto value=g.value[k];if(value==255)continue;
                    auto p=unpack(k);
                    snprintf(line,sizeof(line),"%ld\t%d\t%d\t%d\t%d\n",int64_t(d),p.x,p.y,p.z,value==1?1:value+16);
                    rows[i]+=line;
                }
                continue;
            }
            auto c=g.best<false>(true,mixed);
            if(c.size<(mixed?42:43))continue;
            auto f=g.best<true>(true,mixed);
            if(!mixed && c.size<51 && f.size<43)continue;
            Raw l(d+salt(20));if(!gate(l,20))abort();auto p=position(l,20);
            int x=(p.x<=6?-1:(p.x>=9)),z=(p.z<=6?-1:(p.z>=9));
            const char* where=!x&&!z?"interior":!x||!z?"edge":z<0?(x<0?"NW":"NE"):(x<0?"SW":"SE");
            char line[220];
            snprintf(line,sizeof(line),"%ld\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n",int64_t(d),argv[1],where,p.x,p.y,p.z,c.size,c.fossil,f.size,c.lo.x,c.lo.y,c.lo.z,c.hi.x,c.hi.y,c.hi.z);
            rows[i]=line;
        }
        for(auto& s:rows)fputs(s.c_str(),stdout);
    }
    return ferror(stdin)||ferror(stdout);
}
