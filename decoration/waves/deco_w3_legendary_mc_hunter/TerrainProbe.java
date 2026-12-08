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

    private static String coord(BlockPos p) { return p.getX()+","+p.getY()+","+p.getZ(); }
    private static void probe(String[] args) throws Exception {
        String type=args[0];
        int cx=Integer.parseInt(args[2]), cz=Integer.parseInt(args[3]);
        long d=Long.parseLong(args[args.length==5?4:9]);
        int step=type.equals("cactus")?9:3, index=type.equals("cactus")?74:type.equals("fossil")?1:3;
        Trace.reset(d,10000*step+index);
        long seed = Long.parseLong(args[1]);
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
            var generator = level.getChunkSource().getGenerator();
            var order = FeatureSorter.buildFeaturesPerStep(List.copyOf(generator.getBiomeSource().possibleBiomes()),
                                                           b -> generator.getBiomeGenerationSettings(b).features(), true);
            var registry = level.registryAccess().registryOrThrow(Registries.PLACED_FEATURE);
            var feature=registry.get(ResourceLocation.withDefaultNamespace(type.equals("cactus")?"patch_cactus_desert":
                type.equals("fossil")?"fossil_lower":"monster_room_deep"));
            if(order.get(step).features().indexOf(feature)!=index) throw new AssertionError("registry");
            var rng=new net.minecraft.world.level.levelgen.WorldgenRandom(new net.minecraft.world.level.levelgen.XoroshiroRandomSource(0));
            if(rng.setDecorationSeed(seed,cx*16,cz*16)!=d) throw new AssertionError("decoration seed");
            level.getChunk(cx,cz);
            // Load every touched chunk to FULL before measuring the final block states.
            for(var p:List.copyOf(Trace.writes.keySet())) level.getChunkAt(p);
            var points=new ArrayList<String>();
            var spawners=new ArrayList<BlockPos>();
            var bases=new HashSet<BlockPos>();
            int score=0,bones=0;
            BlockPos pos=null;
            for(var e:Trace.writes.entrySet()){
                var p=e.getKey();
                var state=level.getBlockState(p);
                switch(e.getValue()){
                    case "cactus" -> {
                        if(!state.is(Blocks.CACTUS)) continue;
                        while(level.getBlockState(p.below()).is(Blocks.CACTUS)) p=p.below();
                        if(!bases.add(p)) continue;
                        int height=1; while(level.getBlockState(p.above(height)).is(Blocks.CACTUS)) height++;
                        points.add(coord(p)+","+height);
                        if(height>score){ score=height; pos=p; }
                    }
                    case "diamond" -> { if(state.is(Blocks.DEEPSLATE_DIAMOND_ORE)){score++; points.add(coord(p)); if(pos==null) pos=p;} }
                    case "bone" -> { if(state.is(Blocks.BONE_BLOCK)) bones++; }
                    case "spawner" -> {
                        if(!state.is(Blocks.SPAWNER)) continue;
                        var nbt=level.getBlockEntity(p).saveWithoutMetadata(level.registryAccess());
                        String mob=nbt.getCompound("SpawnData").getCompound("entity").getString("id");
                        if(mob.isBlank()) throw new AssertionError(nbt);
                        points.add(coord(p)+","+mob);
                        spawners.add(p); score++; if(pos==null) pos=p;
                    }
                }
            }
            var pair=new ArrayList<String>();
            for(int a=0;a<spawners.size();a++) for(int b=a+1;b<spawners.size();b++)
                pair.add(String.format(Locale.ROOT,"%.4f",Math.sqrt(spawners.get(a).distSqr(spawners.get(b)))));
            var origin=Trace.origins.keySet().stream().findFirst().orElse(new BlockPos(cx*16,64,cz*16));
            String biome=level.getBiome(origin).unwrapKey().orElseThrow().location().getPath();
            System.out.printf(Locale.ROOT,"%s\t%d\t%d\t%d\t%d\t%s\t%s\t%s\t%d\t%d\t%.2f\t%s\t%s\t%s\t%s%n",
                type,seed,cx,cz,d,coord(spawn),biome,pos==null?"-":coord(pos),score,bones,
                pos==null?0:Math.hypot((double)pos.getX()-spawn.getX(),(double)pos.getZ()-spawn.getZ()),
                String.join("|",points),String.join("|",pair),
                String.join("|",Trace.origins.entrySet().stream().map(e->coord(e.getKey())+","+e.getValue()).toList()),
                String.join("|",Trace.draws));
            server.stopServer();
        } finally {
            try (var files = Files.walk(dir)) {
                for (var f : files.sorted(Comparator.reverseOrder()).toList()) Files.delete(f);
            }
        }
    }
}
