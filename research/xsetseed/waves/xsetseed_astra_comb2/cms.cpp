#include "cryptominisat.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/resource.h>
using namespace CMSat;
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv) {
    int n,vars,clauses,xors,depth;
    if(scanf("%d%d%d%d%d",&n,&vars,&clauses,&xors,&depth)!=5) return 2;
    SATSolver s;
    const std::string mode=argv[1];
    const double budget=std::stod(argv[2]);
    if(mode=="gauss" || mode=="verbose" || mode=="wideverbose" || mode=="widegauss") {
        s.set_allow_otf_gauss();
        s.set_min_matrix_rows(2);
        s.set_max_num_matrices(10);
        s.set_option("autodisablegauss","0");
    }
    if(mode=="wideverbose" || mode=="widegauss"){s.set_option("maxmatrixrows","24000");s.set_option("maxmatrixcols","24000");}
    if(mode=="nogauss" || mode=="nogverbose") s.set_max_num_matrices(0);
    if(mode=="verbose" || mode=="nogverbose" || mode=="wideverbose" || mode=="defaultverbose") s.set_verbosity(2);
    s.new_vars(vars);
    auto read=[](int sz){
        std::vector<Lit> v;
        for(int i=0;i<sz;i++){int x;if(scanf("%d",&x)!=1)std::exit(2);v.emplace_back(std::abs(x)-1,x<0);}
        return v;
    };
    for(int i=0;i<clauses;i++){int z;if(scanf("%d",&z)!=1)return 2;s.add_clause(read(z));}
    for(int i=0;i<xors;i++){int z,k;if(scanf("%d%d",&z,&k)!=2)return 2;s.add_xor_clause(read(z),bool(k));}
    auto seeds=read(n), branch=read(depth);
    const auto start=Clock::now();
    const auto cpu=std::clock();
    int cubes=0; bool complete=true;
    const char* checkpoint=std::getenv("XSETSEED_PROGRESS");
    auto save=[&](bool finished,const std::vector<uint64_t>& solutions){
        if(!checkpoint)return;
        std::string tmp=std::string(checkpoint)+".tmp";
        std::ofstream file(tmp);
        file<<"{\"complete\":"<<(finished?"true":"false")<<",\"conflicts\":"<<s.get_sum_conflicts()<<",\"decisions\":"<<s.get_sum_decisions()
            <<",\"propagations\":"<<s.get_sum_propagations()<<",\"cpu\":"<<double(std::clock()-cpu)/CLOCKS_PER_SEC
            <<",\"seconds\":"<<std::chrono::duration<double>(Clock::now()-start).count()<<",\"solutions\":[";
        for(size_t i=0;i<solutions.size();i++)file<<(i?",":"")<<solutions[i];
        file<<"]}\n";file.close();if(!file || std::rename(tmp.c_str(),checkpoint)!=0)std::exit(5);
    };
    std::vector<uint64_t> answers;
    std::vector<Lit> assumptions;
    int first=0,last=1<<depth;
    if(argc>3) {first=std::stoi(argv[3]);last=first+1;}
    for(int j=first;j<last && complete;j++) {
        assumptions.clear();
        for(int k=0;k<depth;k++) assumptions.push_back(j>>k&1?branch[k]:~branch[k]);
        for(;;) {
            double left=budget-double(std::clock()-cpu)/CLOCKS_PER_SEC;
            if(left<=0){complete=false;break;}
            s.set_max_time(left);
            if(checkpoint)s.set_max_confl(150000);
            auto res=s.solve(&assumptions);
            if(res==l_False){cubes++;break;}
            if(res!=l_True){if(checkpoint){save(false,answers);continue;}complete=false;break;}
            std::vector<Lit> block;uint64_t u=0;
            for(int k=0;k<n;k++) {
                auto b=s.get_model()[seeds[k].var()]; if(b==l_Undef)return 3;
                bool val=(b==l_True)^seeds[k].sign();
                u|=uint64_t(val)<<k;block.push_back(val?~seeds[k]:seeds[k]);
            }
            answers.push_back(u);s.add_clause(block);save(false,answers);
        }
    }
    save(complete,answers);
    if(mode=="verbose" || mode=="nogverbose" || mode=="wideverbose" || mode=="defaultverbose") s.print_stats();
    rusage usage{};getrusage(RUSAGE_SELF,&usage);
    printf("{\"version\":\"%s\",\"complete\":%s,\"cubes_done\":%d,\"seconds\":%.9f,\"cpu\":%.9f,\"conflicts\":%lu,\"decisions\":%lu,\"propagations\":%lu,\"rss_kib\":%ld,\"solutions\":[",s.get_version(),complete?"true":"false",cubes,std::chrono::duration<double>(Clock::now()-start).count(),double(std::clock()-cpu)/CLOCKS_PER_SEC,s.get_sum_conflicts(),s.get_sum_decisions(),s.get_sum_propagations(),usage.ru_maxrss);
    for(size_t i=0;i<answers.size();i++) printf("%s%lu",i?",":"",answers[i]);
    puts("]}");
}
