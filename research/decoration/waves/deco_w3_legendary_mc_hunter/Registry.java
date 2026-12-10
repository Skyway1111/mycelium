import java.util.*;
import net.minecraft.SharedConstants;
import net.minecraft.server.Bootstrap;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.world.level.biome.FeatureSorter;
import net.minecraft.world.level.levelgen.presets.WorldPresets;
import net.minecraft.world.level.levelgen.placement.PlacedFeature;
import net.minecraft.world.level.levelgen.feature.ConfiguredFeature;
import com.mojang.serialization.JsonOps;

public class Registry {
    public static void main(String[] args) {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        var lookup = VanillaRegistries.createLookup();
        var source = lookup.lookupOrThrow(Registries.WORLD_PRESET).getOrThrow(WorldPresets.NORMAL)
            .value().createWorldDimensions().overworld().getBiomeSource();
        var order = FeatureSorter.buildFeaturesPerStep(List.copyOf(source.possibleBiomes()),
            b -> b.value().getGenerationSettings().features(), true);
        var registry = lookup.lookupOrThrow(Registries.PLACED_FEATURE);
        var ops = lookup.createSerializationContext(JsonOps.INSTANCE);
        var names = Set.of("patch_cactus_desert","patch_cactus_decorated","monster_room","monster_room_deep","fossil_lower");
        System.out.printf("feature\tstep\tindex\tbiomes\tplaced\tconfigured%n");
        for (var h : registry.listElements().toList()) {
            String name = h.key().location().getPath();
            if (!names.contains(name)) continue;
            var f = h.value();
            int step=0;
            while (!order.get(step).features().contains(f)) step++;
            var biomes = source.possibleBiomes().stream().filter(b -> b.value().getGenerationSettings().hasFeature(f))
                .map(b -> b.unwrapKey().orElseThrow().location().getPath()).sorted().toList();
            System.out.printf("%s\t%d\t%d\t%s\t%s\t%s%n",name,step,order.get(step).features().indexOf(f),
                String.join(",",biomes),PlacedFeature.DIRECT_CODEC.encodeStart(ops,f).getOrThrow(),
                ConfiguredFeature.DIRECT_CODEC.encodeStart(ops,f.feature().value()).getOrThrow());
        }
        System.exit(0);
    }
}
