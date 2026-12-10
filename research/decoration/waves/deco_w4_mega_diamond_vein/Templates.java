import net.minecraft.nbt.*;
import java.util.*;
public class Templates {
    public static void main(String[] args)throws Exception{
        for(String part:new String[]{"spine","skull"})for(int i=1;i<=4;i++)for(String suffix:new String[]{"","_coal"}){
            String name=part+"_"+i+suffix;
            try(var in=Templates.class.getResourceAsStream("/data/minecraft/structure/fossil/"+name+".nbt")){
                var nbt=NbtIo.readCompressed(in,NbtAccounter.unlimitedHeap());
                var size=nbt.getList("size",3);
                var points=new ArrayList<int[]>();
                for(var tag:nbt.getList("blocks",10)){
                    var pos=((CompoundTag)tag).getList("pos",3);
                    points.add(new int[]{pos.getInt(0),pos.getInt(1),pos.getInt(2)});
                }
                points.sort(Comparator.<int[]>comparingInt(p->p[1]).thenComparingInt(p->p[0]).thenComparingInt(p->p[2]));
                System.out.printf("%s %d %d %d %d",name,size.getInt(0),size.getInt(1),size.getInt(2),points.size());
                for(var p:points)System.out.printf(" %d %d %d",p[0],p[1],p[2]);
                System.out.println();
            }
        }
    }
}
