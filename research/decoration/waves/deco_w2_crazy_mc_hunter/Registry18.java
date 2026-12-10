import com.mojang.serialization.JsonOps;
import net.minecraft.SharedConstants;
import net.minecraft.server.Bootstrap;
import net.minecraft.data.BuiltinRegistries;
import net.minecraft.data.worldgen.placement.CavePlacements;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.levelgen.placement.PlacedFeature;
import net.minecraft.world.level.levelgen.feature.configurations.GeodeConfiguration;

public class Registry18 {
    public static void main(String[] args) {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        var source = MultiNoiseBiomeSource.Preset.OVERWORLD.biomeSource(BuiltinRegistries.BIOME);
        var geode = CavePlacements.AMETHYST_GEODE;
        int index = source.featuresPerStep().get(2).features().indexOf(geode);
        var config = (GeodeConfiguration)geode.getFeatures().findFirst().orElseThrow().config;
        var placement = PlacedFeature.DIRECT_CODEC.encodeStart(JsonOps.INSTANCE, geode).result().orElseThrow();
        System.out.printf("%s%n", "step=2 index=" + index + " placement=" + placement + " points="
            + config.distributionPoints + " crackChance=" + config.geodeCrackSettings.generateCrackChance);
        if (index != 2 || config.distributionPoints.getMinValue() != 3 ||
            config.distributionPoints.getMaxValue() != 4 || config.geodeCrackSettings.generateCrackChance != 0.95)
            throw new AssertionError("vanilla geode config changed");
    }
}
