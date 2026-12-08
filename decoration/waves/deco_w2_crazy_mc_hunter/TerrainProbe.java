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
            while ((line = input.readLine()) != null) probe(line.split(" "));
        }
        System.exit(0);
    }

    private static void probe(String[] args) throws Exception {
        PlacementTrace.results.clear();
        long seed = Long.parseLong(args[0]);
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
            var feature = registry.get(ResourceLocation.withDefaultNamespace("amethyst_geode"));
            if (order.get(2).features().indexOf(feature) != 2) throw new AssertionError("feature order changed");
            for (int i = 1; i < args.length; i += 3) {
                var origin = new BlockPos(Integer.parseInt(args[i]), Integer.parseInt(args[i + 1]),
                                          Integer.parseInt(args[i + 2]));
                var center = origin.offset(5, 5, 5);
                int amethyst = 0, budding = 0, calcite = 0;
                BlockPos closest = null;
                for (var p : BlockPos.betweenClosed(center.offset(-10, -10, -10), center.offset(10, 10, 10))) {
                    var state = level.getBlockState(p);
                    if (state.is(Blocks.AMETHYST_BLOCK)) amethyst++;
                    if (state.is(Blocks.CALCITE)) calcite++;
                    if (state.is(Blocks.BUDDING_AMETHYST)) {
                        budding++;
                        if (closest == null || center.distSqr(p) < center.distSqr(closest)) closest = p.immutable();
                    }
                }
                var placed = PlacementTrace.results.get(origin);
                System.out.printf(Locale.ROOT, "PROBE\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%d\t%d\t%d\t%s\t%s%n",
                    seed, origin.getX(), origin.getY(), origin.getZ(), spawn.getX(), spawn.getY(), spawn.getZ(),
                    level.getBiome(origin).unwrapKey().orElseThrow().location(), amethyst, budding, calcite,
                    closest == null ? "none" : closest.toShortString(), placed == null ? "skipped" : placed.toString());
            }
            server.stopServer();
        } finally {
            try (var files = Files.walk(dir)) {
                for (var f : files.sorted(Comparator.reverseOrder()).toList()) Files.delete(f);
            }
        }
    }
}
