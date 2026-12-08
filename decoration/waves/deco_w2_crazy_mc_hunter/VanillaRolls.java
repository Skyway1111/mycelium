import java.nio.file.Files;
import java.nio.file.Path;
import net.minecraft.world.level.levelgen.WorldgenRandom;
import net.minecraft.world.level.levelgen.XoroshiroRandomSource;

public class VanillaRolls {
    public static void main(String[] args) throws Exception {
        var direct = new XoroshiroRandomSource(0L);
        var wrapped = new WorldgenRandom(new XoroshiroRandomSource(0L));
        if (args[0].equals("vectors")) {
            int compared = 0, retries = 0;
            for (String line : Files.readAllLines(Path.of(args[1]))) {
                String[] v = line.split(" ");
                long seed = Long.parseLong(v[0]);
                int bound = Integer.parseInt(v[1]);
                direct.setSeed(seed);
                wrapped.setSeed(seed);
                int start = wrapped.getCount();
                for (int i = 2; i < v.length; i += 2) {
                    if (direct.nextInt(bound) != Integer.parseInt(v[i]) ||
                        wrapped.nextInt(bound) != Integer.parseInt(v[i + 1]))
                        throw new AssertionError("bounded draw " + line);
                    compared += 2;
                }
                retries += wrapped.getCount() - start - (v.length - 2) / 2;
            }
            if (retries == 0) throw new AssertionError("did not exercise rejection");
            System.out.printf("bounded_draws=%d wrapper_retries=%d%n", compared, retries);
            return;
        }
        int index = Integer.parseInt(args[1]), step = Integer.parseInt(args[2]);
        int count = 0;
        try (var input = Files.newBufferedReader(Path.of(args[0]))) {
            String header = input.readLine();
            boolean world = header.contains("\tworldSeed\t");
            String line;
            while ((line = input.readLine()) != null) {
                String[] fields = line.split("\t");
                int i = 0;
                long d = Long.parseLong(fields[i++]);
                if (world) {
                    long w = Long.parseLong(fields[i++]);
                    int x = Integer.parseInt(fields[i++]), z = Integer.parseInt(fields[i++]);
                    if (wrapped.setDecorationSeed(w, 16 * x, 16 * z) != d)
                        throw new AssertionError("decoration seed " + line);
                }
                wrapped.setFeatureSeed(d, index, step);
                if (Long.parseLong(fields[i++]) != d + index + 10000 * step)
                    throw new AssertionError("feature seed " + line);
                float rarity = wrapped.nextFloat();
                int x = wrapped.nextInt(16), z = wrapped.nextInt(16);
                int y = -58 + wrapped.nextInt(89), points = 3 + wrapped.nextInt(2);
                double size = wrapped.nextDouble();
                float crack = wrapped.nextFloat();
                long[] rolls = {y, x, z, points, (long)(rarity * 0x1p24),
                                (long)(size * 0x1p53), (long)(crack * 0x1p24)};
                for (long value : rolls) {
                    if (Long.parseLong(fields[i++]) != value)
                        throw new AssertionError("draw mismatch " + line);
                }
                if (rarity >= 1.0F / 24 || y < 28 || points != 4 || crack < 0.95)
                    throw new AssertionError("score " + line);
                count++;
            }
        }
        System.out.println("verified=" + count + " file=" + args[0]);
    }
}
