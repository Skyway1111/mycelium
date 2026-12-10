import java.nio.file.*;
import java.util.*;
import com.mojang.serialization.Lifecycle;
import net.minecraft.SharedConstants;
import net.minecraft.Util;
import net.minecraft.commands.Commands;
import net.minecraft.core.*;
import net.minecraft.core.registries.Registries;
import net.minecraft.gametest.framework.GameTestServer;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.*;
import net.minecraft.server.level.progress.ChunkProgressListener;
import net.minecraft.server.level.progress.LoggerChunkProgressListener;
import net.minecraft.server.packs.repository.*;
import net.minecraft.server.players.PlayerList;
import net.minecraft.util.datafix.DataFixers;
import net.minecraft.world.Difficulty;
import net.minecraft.world.level.*;
import net.minecraft.world.level.biome.FeatureSorter;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.dimension.LevelStem;
import net.minecraft.world.level.levelgen.WorldOptions;
import net.minecraft.world.level.levelgen.presets.WorldPresets;
import net.minecraft.world.level.storage.*;

// Offline chunk generation using the vanilla NORMAL preset, structures and default data.
public class TerrainProbe {
    public static void main(String[] args) throws Exception {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        if (args.length != 0) probe(args);
        else try (var input = new java.io.BufferedReader(new java.io.InputStreamReader(System.in))) {
            String line;
            while ((line = input.readLine()) != null) if(!line.isBlank()) probe(line.trim().split("\\s+"));
        }
        System.exit(0);
    }

    private static boolean diamond(net.minecraft.world.level.block.state.BlockState s){return s.is(Blocks.DIAMOND_ORE)||s.is(Blocks.DEEPSLATE_DIAMOND_ORE);}
    private static String coord(BlockPos p) { return p.getX()+","+p.getY()+","+p.getZ(); }
    private static void probe(String[] args) throws Exception {
        long seed=Long.parseLong(args[0]);
        int cx=Integer.parseInt(args[1]),cz=Integer.parseInt(args[2]);
        Trace.reset(cx,cz,args.length>3);
        var dir = Files.createTempDirectory(Path.of(".build"), "terrain-");
        try (var access = LevelStorageSource.createDefault(dir).createAccess("world")) {
            var packs = ServerPacksSource.createVanillaTrustedRepository();
            var config = WorldDataConfiguration.DEFAULT;
            var settings = new LevelSettings("probe", GameType.SURVIVAL, false, Difficulty.NORMAL,
                                             false, new GameRules(), config);
            var loader = new WorldLoader.InitConfig(new WorldLoader.PackConfig(packs, config, false, true),
                                                     Commands.CommandSelection.DEDICATED, 4);
            WorldStem stem = Util.blockUntilDone(executor -> WorldLoader.load(loader, ctx -> {
                var empty = new MappedRegistry<LevelStem>(Registries.LEVEL_STEM, Lifecycle.stable()).freeze();
                var dimensions = ctx.datapackWorldgen().registryOrThrow(Registries.WORLD_PRESET)
                    .getHolderOrThrow(WorldPresets.NORMAL).value().createWorldDimensions().bake(empty);
                var data = new PrimaryLevelData(settings, new WorldOptions(seed, true, false),
                                                dimensions.specialWorldProperty(), dimensions.lifecycle());
                return new WorldLoader.DataLoadOutput<>(data, dimensions.dimensionsRegistryAccess());
            }, WorldStem::new, Util.backgroundExecutor(), executor)).get();
            var ctor = GameTestServer.class.getDeclaredConstructor(Thread.class,
                LevelStorageSource.LevelStorageAccess.class, PackRepository.class, WorldStem.class,
                Collection.class, BlockPos.class);
            ctor.setAccessible(true);
            var server = ctor.newInstance(Thread.currentThread(), access, packs, stem, List.of(), BlockPos.ZERO);
            server.setPlayerList(new PlayerList(server, server.registries(),
                new PlayerDataStorage(access, DataFixers.getDataFixer()), 1) {});
            var create = MinecraftServer.class.getDeclaredMethod("createLevels", ChunkProgressListener.class);
            create.setAccessible(true);
            create.invoke(server, LoggerChunkProgressListener.createCompleted());
            var level = server.overworld();
            var spawn = level.getSharedSpawnPos();
            var found=new HashSet<BlockPos>();
            for(int x=cx-1;x<=cx+1;x++)for(int z=cz-1;z<=cz+1;z++)level.getChunk(x,z);
            for(int x=cx-1;x<=cx+1;x++)for(int z=cz-1;z<=cz+1;z++){
                var chunk=level.getChunk(x,z);
                for(int i=0;i<chunk.getSectionsCount();i++){
                    var section=chunk.getSection(i);
                    if(!section.maybeHas(TerrainProbe::diamond))continue;
                    int base=chunk.getSectionYFromSectionIndex(i)*16;
                    for(int xx=0;xx<16;xx++)for(int yy=0;yy<16;yy++)for(int zz=0;zz<16;zz++)
                        if(diamond(section.getBlockState(xx,yy,zz)))found.add(new BlockPos(x*16+xx,base+yy,z*16+zz));
                }
            }
            // Close components that touch the scan boundary using FULL neighboring chunks.
            var edge=new ArrayDeque<BlockPos>();
            for(var p:found)if(p.getX()==(cx-1)*16 || p.getX()==(cx+2)*16-1 ||
                p.getZ()==(cz-1)*16 || p.getZ()==(cz+2)*16-1)edge.add(p);
            var seen=new HashSet<BlockPos>();
            while(!edge.isEmpty()){
                var p=edge.remove();
                for(var q:BlockPos.betweenClosed(p.offset(-1,-1,-1),p.offset(1,1,1))){
                    int x=q.getX()>>4,z=q.getZ()>>4;
                    if(Math.abs(x-cx)<=1 && Math.abs(z-cz)<=1)continue;
                    var k=q.immutable();
                    if(seen.add(k) && diamond(level.getBlockState(k)) && found.add(k))edge.add(k);
                }
            }
            for(var p:found.stream().sorted().toList()){
                var src=Trace.writes.get(p);
                if(src==null)throw new AssertionError("missing provenance "+p);
                var biome=level.getBiome(p).unwrapKey().orElseThrow().location().getPath();
                System.out.printf("%d\t%d\t%d\t%s\t%s\t%s\t%d\t%d\t%d%n",seed,cx,cz,coord(spawn),coord(p),biome,src.id(),src.cx(),src.cz());
            }
            if(args.length>3){
                Files.writeString(Path.of(args[3]),String.join("",Trace.streams));
                var fossils=new ArrayList<String>();
                for(String stream:Trace.streams){
                    String[] header=stream.substring(0,stream.indexOf('\n')).split(" ");
                    if(!header[2].equals("1") || !stream.contains("\nW "))continue;
                    int fx=Integer.parseInt(header[3]),fz=Integer.parseInt(header[4]);
                    var rng=new net.minecraft.world.level.levelgen.WorldgenRandom(new net.minecraft.world.level.levelgen.XoroshiroRandomSource(0));
                    rng.setFeatureSeed(Long.parseLong(header[1]),1,3);
                    rng.nextFloat();int x=fx*16+rng.nextInt(16),z=fz*16+rng.nextInt(16);
                    var p=new BlockPos(x,-64+rng.nextInt(57),z);
                    if(!stream.contains("\nP "+Trace.xyz(p)+"\n"))throw new AssertionError("fossil origin");
                    int rotation=rng.nextInt(4),template=rng.nextInt(8);
                    var biome=level.getBiome(p).unwrapKey().orElseThrow().location().getPath();
                    if(!Set.of("desert","swamp","mangrove_swamp").contains(biome))throw new AssertionError("fossil biome "+biome);
                    fossils.add(seed+"\t"+fx+"\t"+fz+"\t"+coord(p)+"\t"+biome+"\t"+rotation+"\t"+
                        (template<4?"spine_":"skull_")+(template%4+1));
                }
                Files.write(Path.of(args[3]+".fossils"),fossils);
            }
            server.stopServer();
        } finally {
            try (var files = Files.walk(dir)) {
                for (var f : files.sorted(Comparator.reverseOrder()).toList()) Files.delete(f);
            }
        }
    }
}
