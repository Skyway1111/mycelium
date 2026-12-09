import java.nio.file.Files;
import java.nio.file.Path;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.util.Arrays;
import net.minecraft.world.level.levelgen.XoroshiroRandomSource;

public class Bedrock {
    public static void main(String[] args) throws Exception {
        var low = Files.readAllLines(Path.of(args[0])).stream()
                .map(s -> Arrays.stream(s.split(" ")).mapToInt(Integer::parseInt).toArray()).toList();
        var input = new BufferedReader(new InputStreamReader(System.in));
        for (String line; (line = input.readLine()) != null;) {
            String[] fields = line.split("\\s+");
            long seed = Long.parseLong(fields[1]);
            int x = Integer.parseInt(fields[2])*16, z = Integer.parseInt(fields[3])*16;
            var floor = new XoroshiroRandomSource(seed).forkPositional().fromHashOf("minecraft:bedrock_floor").forkPositional();
            boolean clear = low.stream().noneMatch(p -> floor.at(x+p[0],p[1],z+p[2]).nextFloat() < (-59-p[1])/5.0);
            if (clear) System.out.println(line);
        }
    }
}
