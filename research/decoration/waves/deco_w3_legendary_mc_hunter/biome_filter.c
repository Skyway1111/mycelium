#include "generator.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

// Fast first pass for large cactus border batches. Mojang's biome and blocks
// are checked again for every world that reaches the published table.
int main(void) {
    enum { BATCH = 2048 };
    char *lines[BATCH] = {0};
    size_t lengths[BATCH] = {0};
    int accepted[BATCH];
    int threads = omp_get_max_threads();
    Generator *generators = calloc(threads, sizeof(*generators));
    if (!generators) return 1;
    for (int t=0;t<threads;t++) setupGenerator(&generators[t],MC_1_21_1,0);
    for (;;) {
        int n=0;
        while(n<BATCH && getline(lines+n,lengths+n,stdin)>=0) n++;
        if (!n) break;
        #pragma omp parallel for schedule(static)
        for(int i=0;i<n;i++){
            long long w;
            int cx,cz,x,y,z;
            if(sscanf(lines[i],"cactus %lld %d %d %d %d %d",&w,&cx,&cz,&x,&y,&z)!=6) abort();
            Generator *g=generators+omp_get_thread_num();
            applySeed(g,DIM_OVERWORLD,w);
            accepted[i]=getBiomeAt(g,1,16*cx+x,68,16*cz+z)==desert;
        }
        for(int i=0;i<n;i++) if(accepted[i]) fputs(lines[i],stdout);
    }
    free(generators);
    for(int i=0;i<BATCH;i++) free(lines[i]);
    return ferror(stdin) || ferror(stdout);
}
