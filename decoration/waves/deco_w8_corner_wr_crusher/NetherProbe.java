import java.nio.file.*;
import java.util.*;
import com.mojang.serialization.Lifecycle;
import net.minecraft.SharedConstants;
import net.minecraft.Util;
import net.minecraft.commands.Commands;
import net.minecraft.core.*;
import net.minecraft.core.registries.Registries;
import net.minecraft.gametest.framework.GameTestServer;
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

public class NetherProbe {
    public static void main(String[] args) throws Exception {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        if (args.length == 1 && args[0].equals("--salts")) {
            probe(new String[]{"1", "0", "0", "--salts"});
        } else if (args.length >= 3) {
            probe(args);
        } else {
            try (var in = new java.io.BufferedReader(new java.io.InputStreamReader(System.in))) {
                String line;
                while ((line = in.readLine()) != null) if (!line.isBlank()) probe(line.trim().split("\\s+"));
            }
        }
        System.exit(0);
    }

    private static void probe(String[] args) throws Exception {
        long seed = Long.parseLong(args[0]);
        int cx = Integer.parseInt(args[1]), cz = Integer.parseInt(args[2]);
        boolean saltsOnly = args.length > 3 && args[3].equals("--salts");
        var dir = Files.createTempDirectory(Path.of(".build"), "nether-");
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
            var level = server.getLevel(Level.NETHER);
            if (saltsOnly) {
                var gen = level.getChunkSource().getGenerator();
                var f = net.minecraft.world.level.chunk.ChunkGenerator.class.getDeclaredField("featuresPerStep");
                f.setAccessible(true);
                @SuppressWarnings("unchecked")
                var steps = ((java.util.function.Supplier<List<FeatureSorter.StepFeatureData>>) f.get(gen)).get();
                var reg = level.registryAccess().registryOrThrow(Registries.PLACED_FEATURE);
                for (int s = 0; s < steps.size(); s++) {
                    var feats = steps.get(s).features();
                    for (int i = 0; i < feats.size(); i++) {
                        var key = reg.getKey(feats.get(i));
                        if (key != null && key.getPath().contains("debris")) {
                            System.out.printf("SALT step=%d idx=%d salt=%d feature=%s%n", s, i, s * 10000 + i, key);
                        }
                    }
                }
                // Also dump actual ancient debris in chunks (0,0) for seed=1 to audit our C++ simulator!
                for (int x = -1; x <= 1; x++) for (int z = -1; z <= 1; z++) level.getChunk(x, z);
                var c0 = level.getChunk(0, 0);
                for (int i = 0; i < c0.getSectionsCount(); i++) {
                    var sec = c0.getSection(i);
                    int by = c0.getSectionYFromSectionIndex(i) * 16;
                    for (int xx = 0; xx < 16; xx++) for (int yy = 0; yy < 16; yy++) for (int zz = 0; zz < 16; zz++) {
                        if (sec.getBlockState(xx, yy, zz).is(Blocks.ANCIENT_DEBRIS)) {
                            System.out.printf("SAMPLE_DEBRIS %d %d %d%n", xx, by + yy, zz);
                        }
                    }
                }
                return;
            }
            var found = new HashSet<BlockPos>();
            for (int x = cx - 1; x <= cx + 1; x++)
                for (int z = cz - 1; z <= cz + 1; z++) level.getChunk(x, z);
            for (int x = cx - 1; x <= cx + 1; x++) {
                for (int z = cz - 1; z <= cz + 1; z++) {
                    var chunk = level.getChunk(x, z);
                    for (int i = 0; i < chunk.getSectionsCount(); i++) {
                        var sec = chunk.getSection(i);
                        if (!sec.maybeHas(s -> s.is(Blocks.ANCIENT_DEBRIS))) continue;
                        int by = chunk.getSectionYFromSectionIndex(i) * 16;
                        for (int xx = 0; xx < 16; xx++)
                            for (int yy = 0; yy < 16; yy++)
                                for (int zz = 0; zz < 16; zz++)
                                    if (sec.getBlockState(xx, yy, zz).is(Blocks.ANCIENT_DEBRIS))
                                        found.add(new BlockPos(x * 16 + xx, by + yy, z * 16 + zz));
                    }
                }
            }
            // Compute best 6-connected and 26-connected component!
            int best6 = 0, best26 = 0;
            BlockPos bestPos6 = null, bestPos26 = null;
            for (int mode = 0; mode < 2; mode++) {
                boolean faceOnly = (mode == 0);
                var seen = new HashSet<BlockPos>();
                for (var start : found) {
                    if (!seen.add(start)) continue;
                    var q = new ArrayDeque<BlockPos>();
                    q.add(start);
                    int cnt = 0;
                    while (!q.isEmpty()) {
                        var p = q.remove();
                        cnt++;
                        for (int dx = -1; dx <= 1; dx++)
                            for (int dy = -1; dy <= 1; dy++)
                                for (int dz = -1; dz <= 1; dz++) {
                                    int m = Math.abs(dx) + Math.abs(dy) + Math.abs(dz);
                                    if (m == 0 || (faceOnly && m != 1)) continue;
                                    var np = p.offset(dx, dy, dz);
                                    if (found.contains(np) && seen.add(np)) q.add(np);
                                }
                    }
                    if (faceOnly && cnt > best6) { best6 = cnt; bestPos6 = start; }
                    if (!faceOnly && cnt > best26) { best26 = cnt; bestPos26 = start; }
                }
            }
            String pos6 = bestPos6 == null ? "none" : (bestPos6.getX() + " " + bestPos6.getY() + " " + bestPos6.getZ());
            String pos26 = bestPos26 == null ? "none" : (bestPos26.getX() + " " + bestPos26.getY() + " " + bestPos26.getZ());
            String biome = bestPos26 == null ? "none" : level.getBiome(bestPos26).unwrapKey().orElseThrow().location().getPath();
            if (args.length > 3 && args[3].equals("--dump")) for (var bp : found.stream().sorted().toList()) System.out.printf("BLK %d %d %d%n", bp.getX(), bp.getY(), bp.getZ());
            System.out.printf("VERIFIED\tseed=%d\tcx=%d\tcz=%d\ttotal=%d\tface6=%d\tall26=%d\tpos6=(%s)\tpos26=(%s)\tbiome=%s%n",
                              seed, cx, cz, found.size(), best6, best26, pos6, pos26, biome);
        } finally {
            try (var walk = Files.walk(dir)) {
                walk.sorted(Comparator.reverseOrder()).forEach(p -> { try { Files.deleteIfExists(p); } catch (Exception ignored) {} });
            }
        }
    }
}
