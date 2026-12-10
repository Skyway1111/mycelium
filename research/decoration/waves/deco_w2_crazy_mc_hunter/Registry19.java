import java.util.List;
import com.mojang.serialization.JsonOps;
import net.minecraft.SharedConstants;
import net.minecraft.server.Bootstrap;
import net.minecraft.data.BuiltinRegistries;
import net.minecraft.data.worldgen.placement.CavePlacements;
import net.minecraft.world.level.biome.FeatureSorter;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.levelgen.placement.PlacedFeature;
import net.minecraft.world.level.levelgen.feature.ConfiguredFeature;

public class Registry19 {
    public static void main(String[] args) {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        var source = MultiNoiseBiomeSource.Preset.OVERWORLD.biomeSource(BuiltinRegistries.BIOME);
        var order = FeatureSorter.buildFeaturesPerStep(List.copyOf(source.possibleBiomes()),
            b -> b.value().getGenerationSettings().features(), true);
        var geode = CavePlacements.AMETHYST_GEODE.value();
        int index = order.get(2).features().indexOf(geode);
        var placed = PlacedFeature.DIRECT_CODEC.encodeStart(JsonOps.INSTANCE, geode).result().orElseThrow();
        var configured = ConfiguredFeature.DIRECT_CODEC.encodeStart(JsonOps.INSTANCE, geode.feature().value())
            .result().orElseThrow();
        System.out.printf("step=2 index=%d placement=%s configured=%s%n", index, placed, configured);
        if (index != 2) throw new AssertionError("vanilla geode index changed");
    }
}
