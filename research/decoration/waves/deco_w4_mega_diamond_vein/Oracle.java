import java.nio.file.*;
import net.minecraft.world.level.levelgen.*;
public class Oracle {
    public static void main(String[] args)throws Exception{
        var r=new WorldgenRandom(new XoroshiroRandomSource(0));
        int n=0;
        for(String line:Files.readAllLines(Path.of(args[0]))){
            var a=line.split(" ");
            if(a[0].equals("S")){
                long d=Long.parseLong(a[1]);int id=Integer.parseInt(a[2]);
                if(args.length>1 && r.setDecorationSeed(Long.parseLong(args[1]),16*Integer.parseInt(a[3]),16*Integer.parseInt(a[4]))!=d)throw new AssertionError("D");
                r.setFeatureSeed(d,id,id==1?3:6);
            }
            if(a[0].equals("R")){
                if(r.next(Integer.parseInt(a[1]))!=Integer.parseUnsignedInt(a[2]))throw new AssertionError(line);
                n++;
            }
        }
        System.out.println("Mojang replay matched "+n+" live draws.");
    }
}
