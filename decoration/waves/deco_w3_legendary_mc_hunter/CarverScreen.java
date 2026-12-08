package net.minecraft.world.level.levelgen;
import java.util.*;
import com.mojang.serialization.Lifecycle;
import net.minecraft.core.*;
import net.minecraft.core.registries.Registries;
import net.minecraft.world.level.*;
import net.minecraft.world.level.biome.*;
import net.minecraft.world.level.chunk.*;
import net.minecraft.world.level.levelgen.carver.*;

// Record the release carvers' intersected voxels without building unrelated chunk sections.
public class CarverScreen {
    static final LevelHeightAccessor height=LevelHeightAccessor.create(-64,384);
    static net.minecraft.core.Registry<Biome> biomes;
    static List<ConfiguredWorldCarver<?>> carvers;
    static CarvingContext context;
    static void init() {
        var registry=new MappedRegistry<Biome>(Registries.BIOME,Lifecycle.stable());
        var plains=Screen.lookup.lookupOrThrow(Registries.BIOME).getOrThrow(Biomes.PLAINS).value();
        registry.register(Biomes.PLAINS,plains,RegistrationInfo.BUILT_IN);
        biomes=registry.freeze();
        var list=new ArrayList<ConfiguredWorldCarver<?>>();
        plains.getGenerationSettings().getCarvers(GenerationStep.Carving.AIR).forEach(h->list.add(h.value()));
        carvers=List.copyOf(list);
        context=new CarvingContext(Screen.generator,RegistryAccess.EMPTY,height,null,null,Screen.settings.surfaceRule());
    }
    static class Shell extends ProtoChunk {
        ChunkPos location;
        Shell(){ super(new ChunkPos(0,0),UpgradeData.EMPTY,height,biomes,null); }
        public ChunkPos getPos(){return location;}
    }
    static final ThreadLocal<Shell> shells=ThreadLocal.withInitial(Shell::new);
    public static void carve(long seed,int xmin,int xmax,int zmin,int zmax,
                             java.util.function.BiFunction<Integer,Integer,CarvingMask.Mask> collect){
        var shell=shells.get();
        var rng=new WorldgenRandom(new LegacyRandomSource(0));
        for(int cx=xmin>>4;cx<=xmax>>4;cx++) for(int cz=zmin>>4;cz<=zmax>>4;cz++){
            shell.location=new ChunkPos(cx,cz);
            var mask=new CarvingMask(0,-64);
            mask.setAdditionalMask(collect.apply(cx*16,cz*16));
            for(int i=cx-8;i<=cx+8;i++) for(int k=cz-8;k<=cz+8;k++){
                for(int n=0;n<carvers.size();n++){
                    rng.setLargeFeatureSeed(seed+n,i,k);
                    var c=carvers.get(n);
                    if(c.isStartChunk(rng)) c.carve(context,shell,null,rng,null,new ChunkPos(i,k),mask);
                }
            }
        }
    }
    static boolean admits(long seed,int x,int y,int z,int rx,int rz) {
        int[][] openings=new int[2*rx+3][2*rz+3];
        boolean[] failed={false};
        int xmin=x-rx-1,xmax=x+rx+1,zmin=z-rz-1,zmax=z+rz+1;
        carve(seed,xmin,xmax,zmin,zmax,(wx,wz)->(dx,yy,dz)->{
            int xx=wx+dx,zz=wz+dz;
            if(!failed[0] && yy>=y-1 && yy<=y+4 && xx>=xmin && xx<=xmax && zz>=zmin && zz<=zmax){
                if(yy==y-1 || yy==y+4) failed[0]=true;
                if((yy==y || yy==y+1) && (xx==xmin || xx==xmax || zz==zmin || zz==zmax))
                    openings[xx-xmin][zz-zmin] |= 1<<(yy-y);
            }
            return true;
        });
        if(failed[0]) return false;
        int count=0;
        for(var row:openings) for(var v:row) if(v==3) count++;
        return count>=1 && count<=5;
    }
}
