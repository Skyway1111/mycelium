#include "cli.hpp"
#include <bit>
#include <cmath>
#include <cstring>
#include <sstream>
#include <omp.h>

using namespace app;
struct Random {
    Rng state;
    int calls = 0;
    explicit Random(u64 f) : state{mix(f ^ 0x6a09e667f3bcc909ULL),
        mix((f ^ 0x6a09e667f3bcc909ULL) + 0x9e3779b97f4a7c15ULL)} {}
    unsigned bits(int n) { ++calls; return state.next() >> (64-n); }
    int draw(unsigned b) {
        unsigned v = bits(31);
        if (std::has_single_bit(b)) return (u64(v)*b)>>31;
        for (;;) {
            unsigned r = v%b;
            if (v-r+b-1 <= INT32_MAX) return r;
            v = bits(31);
        }
    }
    int delta(int b) { int a=draw(b); return a-draw(b); }
    void floorRolls(int n) { while (n--) draw(4); }
};

struct Roll {
    int score=0, x=0, y=0, z=0, path=0, calls=0;
    std::string detail;
};

// Flat sand and cardinal sand terraces. A successful
// column raises its own support and can invalidate an adjacent placement.
static Roll cactus(u64 f, int chance, int cutoff) {
    Random start(f);
    int gate=start.bits(24);
    if (gate*0x1p-24f >= 1.0f/chance) return {};
    int px=start.draw(16), pz=start.draw(16);
    Roll best;
    for (int path=0;path<13;path++) {
        auto rng=start;
        struct Column { int x,z,base,height; } placed[10];
        int n=0;
        int trace[10][4];
        for (auto &a : trace) {
            int x=rng.delta(8), y=rng.delta(4), z=rng.delta(8);
            int axis=path?(path-1)%4:0;
            int across=axis==0?x:axis==1?-x:axis==2?z:-z;
            int drop=path?1+(path-1)/4:0;
            int base=across>=2?-drop:0;
            int index=n;
            bool allowed=true;
            for (int i=0;i<n;i++) {
                auto c=placed[i];
                int dist=std::abs(c.x-x)+std::abs(c.z-z);
                if (!dist) index=i;
                if (dist==1 && y>=c.base && y<c.base+c.height) allowed=false;
            }
            // A slope face adjacent at y is a solid block and prevents cactus survival.
            if (across==2 && y<0) allowed=false;
            a[0]=x; a[1]=y; a[2]=z; a[3]=0;
            if (allowed && y==base+(index==n?0:placed[index].height)) {
                int bound=rng.draw(3)+1;
                int h=1+rng.draw(bound);
                if (index==n) placed[n++]={x,z,base,0};
                placed[index].height+=h;
                a[3]=h;
            }
        }
        for (int i=0;i<n;i++) if (placed[i].height>=cutoff && placed[i].height>best.score) {
            auto c=placed[i];
            best={c.height,px+c.x,c.base,pz+c.z,path,rng.calls,{}};
            std::ostringstream s;
            s<<gate<<','<<px<<','<<pz;
            for (auto &a : trace) s<<'|'<<a[0]<<','<<a[1]<<','<<a[2]<<','<<a[3];
            best.detail=s.str();
        }
    }
    return best;
}

// Three placements on one column can reach nine blocks. Between these placements
// enumerate the accepted/rejected predicate branches that can advance the patch RNG.
static Roll cactus_wild(u64 f,int cutoff) {
    Random rng(f);
    int gate=rng.bits(24);
    if(gate*0x1p-24f>=1.0f/6) return {};
    int px=rng.draw(16),pz=rng.draw(16);
    unsigned v[80];
    for(auto &n:v) {
        n=rng.bits(31);
        if(n>=2147483646u) return {}; // avoid the rare extra nextInt(3) rejection in this screen
    }
    struct Attempt {int x,y,z,h;};
    Attempt choices[37];
    u64 positions[225]{};
    u64 linked[37]{};
    for(int j=0;j<=36;j++) {
        const auto *w=v+2*j;
        auto &a=choices[j];
        a={int(w[0]>>28)-int(w[1]>>28), int(w[2]>>29)-int(w[3]>>29),
           int(w[4]>>28)-int(w[5]>>28),0};
        unsigned b=w[6]%3+1;
        a.h=1+(std::has_single_bit(b)?int((u64(w[7])*b)>>31):int(w[7]%b));
        auto &bucket=positions[(a.x+7)*15+a.z+7];
        for(u64 u=bucket;u;u&=u-1) {
            int i=std::countr_zero(u);
            auto &first=choices[i];
            if(j-i>=4 && first.y+first.h==a.y) linked[j] |= u64(1)<<i;
        }
        bucket |= u64(1)<<j;
    }
    for(int k=8;k<=36;k++) for(u64 b=linked[k];b;b&=b-1) {
        int j=std::countr_zero(b);
        for(u64 c=linked[j];c;c&=c-1) {
            int i=std::countr_zero(c), height=choices[k].y+choices[k].h-choices[i].y;
            if(height<cutoff) continue;
            for(int mask=0;mask<1024;mask++) {
                int slot=0,matches=0,used=0;
                int slots[10];
                for(int t=0;t<10;t++) {
                    slots[t]=slot;
                    int yes=(mask>>t)&1;
                    if(slot==i || slot==j || slot==k) matches+=yes;
                    else if(yes && choices[slot].x==choices[i].x && choices[slot].z==choices[i].z) break;
                    slot+=3+yes;
                    ++used;
                }
                if(matches!=3 || used!=10) continue;
                std::ostringstream s;
                s<<gate<<','<<px<<','<<pz;
                for(int t=0;t<10;t++) {
                    auto a=choices[slots[t]];
                    s<<'|'<<a.x<<','<<a.y<<','<<a.z<<','<<((mask>>t&1)?a.h:0);
                }
                return {height,px+choices[i].x,choices[i].y,pz+choices[i].z,1000+mask,3+2*slot,s.str()};
            }
        }
    }
    return {};
}

static Roll fossil(u64 f,int cutoff) {
    Random rng(f);
    int gate=rng.bits(24);
    if (gate >= (1<<18)) return {};
    int x=rng.draw(16), z=rng.draw(16), y=rng.draw(57)-64;
    int rot=rng.draw(4), t=rng.draw(8), depth=rng.draw(10);
    if (t!=3) return {}; // spine_4, 121 bone positions and 121 overlay positions
    rng.draw(1);
    int boneRolls=0;
    for (int i=0;i<121;i++) boneRolls+=rng.bits(24)*0x1p-24f<=0.9f;
    rng.draw(1);
    int diamonds=0;
    for (int i=0;i<121;i++) diamonds+=rng.bits(24)*0x1p-24f<=0.1f;
    if (diamonds<cutoff) return {};
    std::ostringstream s;
    s<<gate<<','<<rot<<','<<t<<','<<depth<<','<<boneRolls;
    return {diamonds,x,y,z,0,rng.calls,s.str()};
}

struct Room { int x,z,y,rx,rz; };
static Room room(Random &rng) {
    return {rng.draw(16),rng.draw(16),rng.draw(58)-58,2+rng.draw(2),2+rng.draw(2)};
}
// 0 rock, 1 air, 2 chest, 3 spawner. This cross-section is sufficient for
// equal-Y rooms with a solid floor/roof and a single two-high initial doorway.
struct Floor {
    unsigned char cells[26][26]{};
    unsigned char &at(int x,int z) { return cells[x+5][z+5]; }
    bool admit(Room a) {
        int doors=0;
        for (int x=-a.rx-1;x<=a.rx+1;x++) for (int z=-a.rz-1;z<=a.rz+1;z++)
            if ((std::abs(x)>a.rx || std::abs(z)>a.rz) && at(a.x+x,a.z+z)==1) ++doors;
        return doors>=1 && doors<=5;
    }
    void carve(Room a) {
        for (int x=-a.rx-1;x<=a.rx+1;x++) for (int z=-a.rz-1;z<=a.rz+1;z++) {
            auto &v=at(a.x+x,a.z+z);
            if (std::abs(x)<=a.rx && std::abs(z)<=a.rz) {
                if (v<2) v=1;
            }
        }
    }
    int finish(Room a,Random &rng) {
        rng.floorRolls((2*a.rx+3)*(2*a.rz+3));
        for (int chest=0;chest<2;chest++) for (int j=0;j<3;j++) {
            int x=a.x+rng.draw(2*a.rx+1)-a.rx, z=a.z+rng.draw(2*a.rz+1)-a.rz;
            if (at(x,z)!=1) continue;
            int walls=(at(x-1,z)!=1)+(at(x+1,z)!=1)+(at(x,z-1)!=1)+(at(x,z+1)!=1);
            if (walls==1) { at(x,z)=2; rng.bits(32); rng.bits(32); break; }
        }
        if(at(a.x,a.z)==2) return -2;
        at(a.x,a.z)=3;
        return rng.draw(4);
    }
};

static Roll dungeon(u64 f,int cutoff) {
    Random rng(f);
    Room rooms[4];
    int mobs[4]{-1,-1,-1,-1};
    Floor floor;
    int successes=0;
    for (int i=0;i<4;i++) {
        auto a=rooms[i]=room(rng);
        if (!i) {
            if (a.y< -50) return {};
            floor.at(a.x+a.rx+1,a.z)=1;
        } else if (a.y!=rooms[0].y || !floor.admit(a)) continue;
        floor.carve(a);
        mobs[i]=floor.finish(a,rng);
        if(mobs[i]==-2) return {};
        ++successes;
    }
    if (successes<cutoff) return {};
    int count=0;
    for(auto &row:floor.cells) for (auto v:row) count+=v==3;
    if (count<cutoff) return {};
    std::ostringstream s;
    for(int i=0;i<4;i++) {
        auto a=rooms[i];
        if(i) s<<'|';
        s<<a.x<<','<<a.y<<','<<a.z<<','<<a.rx<<','<<a.rz<<','<<mobs[i];
    }
    return {count,rooms[0].x,rooms[0].y,rooms[0].z,0,rng.calls,s.str()};
}

int main(int argc,char **argv) {
    try {
        if(argc==2 && std::string_view(argv[1])=="raw"){
            // Network byte order so Java's DataInputStream can compare each actual next(k).
            i64 f;
            int n;
            while(std::cin>>f>>n) {
                Random r(f);
                for(int i=0;i<n;i++) {
                    u64 v=r.state.next();
                    if constexpr(std::endian::native==std::endian::little) v=__builtin_bswap64(v);
                    if(std::fwrite(&v,sizeof v,1,stdout)!=1) throw std::runtime_error("write failed");
                }
            }
            return 0;
        }
        if (argc!=6 && argc!=7) throw std::runtime_error("legendary_miner FEATURE mine|box FIRST COUNT|R CUTOFF [WORLD_COUNT_FOR_BOX]");
        std::string name=argv[1],mode=argv[2];
        int salt=(name=="cactus" || name=="cactuswild")?90074:name=="badlands"?90075:name=="dungeon"?30003:name=="fossil"?30001:0;
        if (!salt || (mode!="mine" && mode!="box")) throw std::runtime_error("invalid search");
        u64 first=number(argv[3],true), count=number(argv[4]),side=0;
        int cutoff=number(argv[5]);
        u64 worlds=argc==7?number(argv[6]):1;
        if(!worlds || worlds>1000000 || (mode!="box" && argc==7)) throw std::runtime_error("invalid world count");
        if(mode=="box") {
            if(count>u64(max_radius)) throw std::runtime_error("radius");
            side=2*count+1;
            if(side*side>UINT64_MAX/worlds) throw std::runtime_error("box batch too large");
            count=side*side*worlds;
        } else if(count>modulus) throw std::runtime_error("shard repeats");
        std::vector<Coefficients> coefficients;
        if(side) for(u64 j=0;j<worlds;j++) coefficients.push_back(Coefficients::for_seed(first+16*j));
        auto start=Clock::now();
        u64 hits=0;
        std::puts("decorationSeed\tfeatureSeed\tscore\tx\ty\tz\tpath\tcalls\trolls\tcx\tcz\tworldSeed");
        #pragma omp parallel for reduction(+:hits) schedule(static)
        for(u64 i=0;i<count;i++) {
            i64 cx=0,cz=0;
            u64 d=(first+i)*16390740445785211216ULL;
            u64 world=d;
            if (side) {
                u64 j=i/(side*side);
                world=first+16*j;
                cx=i64(i%side)-i64(side/2); cz=i64(i/side%side)-i64(side/2);
                if (!cx && !cz) continue;
                d=coefficients[j].forward(world,cx,cz);
            }
            u64 f=d+salt;
            Roll r=name=="cactuswild"?cactus_wild(f,cutoff):salt==30001?fossil(f,cutoff):salt==30003?dungeon(f,cutoff):cactus(f,salt==90074?6:13,cutoff);
            if (r.score) {
                std::printf("%ld\t%ld\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%ld\t%ld\t%ld\n",
                    i64(d),i64(f),r.score,r.x,r.y,r.z,r.path,r.calls,r.detail.c_str(),cx,cz,i64(world));
                ++hits;
            }
        }
        double t=seconds(start);
        std::fprintf(stderr,"feature=%s mode=%s first=%lu trials=%lu cutoff=%d hits=%lu seconds=%.6f trials/s=%.0f threads=%d\n",
            name.c_str(),mode.c_str(),first,count-(side?worlds:0),cutoff,hits,t,(count-(side?worlds:0))/t,omp_get_max_threads());
    } catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
}
