#include "generator.h"
static _Thread_local Generator gen;
static _Thread_local int ready;
int fossil_biome(long long w,int x,int y,int z){
    if(!ready){setupGenerator(&gen,MC_1_21_1,0);ready=1;}
    applySeed(&gen,DIM_OVERWORLD,w);
    int id=getBiomeAt(&gen,1,x,y,z);
    return id==desert || id==swamp || id==mangrove_swamp;
}
