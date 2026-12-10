package net.minecraft.world.level.levelgen;
import java.io.*;
import java.util.*;
import net.minecraft.SharedConstants;
import net.minecraft.server.Bootstrap;
import net.minecraft.core.*;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.world.level.biome.*;
import net.minecraft.world.level.levelgen.*;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.presets.WorldPresets;
import net.minecraft.world.level.LevelHeightAccessor;

// A cheap candidate screen. The full server supplies the final block evidence.
public class Screen {
    static net.minecraft.core.HolderLookup.Provider lookup;
    static NoiseBasedChunkGenerator generator;
    static NoiseGeneratorSettings settings;
    static Aquifer.FluidPicker fluids;
    static class Slab extends NoiseChunk {
        Slab(int n,RandomState r,int x,int z,NoiseSettings noise) {
            super(n,r,x,z,noise,DensityFunctions.BeardifierMarker.INSTANCE,settings,fluids,Blender.empty());
        }
        int state() {
            var s=getInterpolatedState();
            return s==null || s.isSolid()?1:s.isAir()?0:2;
        }
    }
    static boolean firstRoom(RandomState state,int x,int y,int z,int rx,int rz) {
        int xmin=x-rx-1,xmax=x+rx+1,zmin=z-rz-1,zmax=z+rz+1;
        int y0=(y-1)&~15, height=(y+4-y0)/16*16+16;
        var noise=NoiseSettings.create(y0,height,1,2);
        int[][] air=new int[xmax-xmin+1][zmax-zmin+1];
        for(int cx=xmin>>4;cx<=xmax>>4;cx++) for(int cz=zmin>>4;cz<=zmax>>4;cz++){
            int x0=cx*16,z0=cz*16;
            var slab=new Slab(4,state,x0,z0,noise);
            slab.initializeForFirstCellX();
            for(int i=0;i<4;i++) {
                slab.advanceCellX(i);
                if(x0+4*i<=xmax && x0+4*i+3>=xmin)
                for(int k=0;k<4;k++) for(int j=0;j<height/8;j++) {
                    if(z0+4*k>zmax || z0+4*k+3<zmin) continue;
                    slab.selectCellYZ(j,k);
                    for(int yy : new int[]{y-1,y,y+1,y+4}) {
                        if ((yy-y0)/8!=j) continue;
                        slab.updateForY(yy,(yy&7)/8.0);
                        for(int dx=0;dx<4;dx++){
                            int xx=x0+4*i+dx;
                            if(xx<xmin || xx>xmax) continue;
                            slab.updateForX(xx,dx/4.0);
                            for(int dz=0;dz<4;dz++){
                                int zz=z0+4*k+dz;
                                if(zz<zmin || zz>zmax) continue;
                                slab.updateForZ(zz,dz/4.0);
                                int b=slab.state();
                                if((yy==y-1 || yy==y+4) && b!=1) return false;
                                if((yy==y || yy==y+1) && b==0 &&
                                    (xx==xmin || xx==xmax || zz==zmin || zz==zmax)) air[xx-xmin][zz-zmin]++;
                            }
                        }
                    }
                }
                slab.swapSlices();
            }
            slab.stopInterpolation();
        }
        int openings=0;
        for (var row:air) for(var a:row) if(a==2) openings++;
        return openings>=1 && openings<=5;
    }
    static int cactusHeight(long d,int x,int z,RandomState state) {
        var rng=new WorldgenRandom(new XoroshiroRandomSource(0));
        rng.setFeatureSeed(d,74,9);
        rng.nextFloat(); rng.nextInt(16); rng.nextInt(16);
        var ground=new HashMap<Long,Integer>();
        java.util.function.IntBinaryOperator base=(a,b)->ground.computeIfAbsent(BlockPos.asLong(a,0,b),key->
            generator.getBaseHeight(a,b,Heightmap.Types.MOTION_BLOCKING,CarverScreen.height,state));
        var cactus=new HashMap<Long,Integer>();
        int py=base.applyAsInt(x,z),best=0;
        for(int i=0;i<10;i++){
            int xx=x+rng.nextInt(8)-rng.nextInt(8), yy=py+rng.nextInt(4)-rng.nextInt(4), zz=z+rng.nextInt(8)-rng.nextInt(8);
            int h=base.applyAsInt(xx,zz);
            long key=BlockPos.asLong(xx,0,zz);
            int before=cactus.getOrDefault(key,0);
            if(h<=62 || yy!=h+before) continue;
            boolean free=true;
            for(var dir:Direction.Plane.HORIZONTAL){
                int a=xx+dir.getStepX(), b=zz+dir.getStepZ();
                if(base.applyAsInt(a,b)+cactus.getOrDefault(BlockPos.asLong(a,0,b),0)>yy) free=false;
            }
            if(free){
                int after=before+net.minecraft.util.valueproviders.BiasedToBottomInt.of(1,3).sample(rng);
                cactus.put(key,after); best=Math.max(best,after);
            }
        }
        return best;
    }
    static String check(String line) {
        String[] a=line.split("\\s+");
        String type=a[0];
        long seed=Long.parseLong(a[1]);
        int x=16*Integer.parseInt(a[2])+Integer.parseInt(a[4]), y=Integer.parseInt(a[5]),
            z=16*Integer.parseInt(a[3])+Integer.parseInt(a[6]);
        if(type.equals("dungeon") && CarverScreen.admits(seed,x,y,z,Integer.parseInt(a[7]),Integer.parseInt(a[8]))) return line;
        var state=RandomState.create(lookup.asGetterLookup(),NoiseGeneratorSettings.OVERWORLD,seed);
        if(type.equals("dungeon")) return firstRoom(state,x,y,z,Integer.parseInt(a[7]),Integer.parseInt(a[8]))?line:null;
        var source=generator.getBiomeSource();
        var biome=new BiomeManager((qx,qy,qz)->source.getNoiseBiome(qx,qy,qz,state.sampler()),BiomeManager.obfuscateSeed(seed));
        var pos=new BlockPos(x,type.equals("cactus")?68:y,z);
        var id=biome.getBiome(pos).unwrapKey().orElseThrow().location().getPath();
        boolean ok=id.equals("desert") || (type.equals("fossil") && (id.equals("swamp") || id.equals("mangrove_swamp")));
        if(ok && type.equals("cactus")){
            int min=Integer.getInteger("cactus.min",6);
            ok=cactusHeight(Long.parseLong(a[9]),x,z,state)>=min;
        }
        return ok?line:null;
    }
    public static void setup() throws Exception {
        var err=System.err; var out=System.out;
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        System.setErr(err); System.setOut(out);
        lookup=VanillaRegistries.createLookup();
        generator=(NoiseBasedChunkGenerator)lookup.lookupOrThrow(Registries.WORLD_PRESET).getOrThrow(WorldPresets.NORMAL).value().createWorldDimensions().overworld();
        settings=generator.generatorSettings().value();
        var m=NoiseBasedChunkGenerator.class.getDeclaredMethod("createFluidPicker",NoiseGeneratorSettings.class);
        m.setAccessible(true);
        fluids=(Aquifer.FluidPicker)m.invoke(null,settings);
        CarverScreen.init();
    }
    public static void main(String[] args) throws Exception {
        setup();
        try(var input=new BufferedReader(new InputStreamReader(System.in))){
            while(true){
                var batch=new ArrayList<String>(128);
                for(int i=0;i<128;i++){String s=input.readLine(); if(s==null) break; batch.add(s);}
                if(batch.isEmpty()) break;
                batch.parallelStream().map(s->{try{return check(s);} catch(Exception e){throw new IllegalStateException(s,e);}}).filter(Objects::nonNull).forEachOrdered(s->System.out.printf("%s%n",s));
            }
        }
        System.exit(0);
    }
}
