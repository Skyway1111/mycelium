import net.minecraft.nbt.*;
import net.minecraft.SharedConstants;
import net.minecraft.server.Bootstrap;
public class FossilTemplates {
    public static void main(String[] args) throws Exception {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        System.out.printf("template\tx\ty\tz\tbonePositions\toverlayPositions%n");
        for (var part : new String[]{"spine", "skull"}) for (int i=1;i<=4;i++) {
            String name = part+"_"+i;
            System.out.print(name);
            for (String suffix : new String[]{"","_coal"}) {
                try (var stream = FossilTemplates.class.getResourceAsStream("/data/minecraft/structure/fossil/"+name+suffix+".nbt")) {
                    var nbt = NbtIo.readCompressed(stream,NbtAccounter.unlimitedHeap());
                    var size = nbt.getList("size",3);
                    if (suffix.isEmpty()) for (int j=0;j<3;j++) System.out.print("\t"+size.getInt(j));
                    System.out.print("\t"+nbt.getList("blocks",10).size());
                    var palette = nbt.getList("palette",10);
                    for (var block : nbt.getList("blocks",10)) {
                        String id=palette.getCompound(((CompoundTag)block).getInt("state")).getString("Name");
                        if (!id.equals("minecraft:"+ (suffix.isEmpty()?"bone_block":"coal_ore"))) throw new AssertionError(id);
                    }
                }
            }
            System.out.println();
        }
        System.exit(0);
    }
}
