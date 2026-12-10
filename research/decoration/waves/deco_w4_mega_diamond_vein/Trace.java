import java.lang.instrument.*;
import java.security.ProtectionDomain;
import java.util.*;
import java.util.concurrent.*;
import net.minecraft.core.*;
import net.minecraft.tags.BlockTags;
import net.minecraft.world.level.WorldGenLevel;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.feature.FeaturePlaceContext;
import net.neoforged.art.relocated.org.objectweb.asm.*;

public class Trace implements ClassFileTransformer {
    record Salt(long d,int id,Object rng) {}
    record Source(int id,int cx,int cz) {}
    static final ThreadLocal<Salt> salt=new ThreadLocal<>();
    static final ThreadLocal<Source> source=new ThreadLocal<>();
    static final ThreadLocal<BlockPos> last=new ThreadLocal<>(), pending=new ThreadLocal<>();
    static final ThreadLocal<StringBuilder> events=new ThreadLocal<>();
    static final Map<BlockPos,Source> writes=new ConcurrentHashMap<>();
    static final List<String> streams=Collections.synchronizedList(new ArrayList<>());
    static boolean audit;
    static int cx,cz;
    static void reset(int x,int z,boolean a){writes.clear();streams.clear();cx=x;cz=z;audit=a;}
    public static void seed(Object rng,long d,int index,int step){
        if((step==6 && index>=18 && index<=21) || (step==3 && index==1)) salt.set(new Salt(d,index,rng));
        else salt.remove();
    }
    public static void begin(Object rng,BlockPos origin){
        var s=salt.get();
        if(s==null || rng!=s.rng()) return;
        int x=origin.getX()>>4,z=origin.getZ()>>4;
        if(Math.abs(x-cx)>4 || Math.abs(z-cz)>4) return;
        source.set(new Source(s.id(),x,z));
        if(audit && Math.abs(x-cx)<=1 && Math.abs(z-cz)<=1)
            events.set(new StringBuilder("S "+s.d()+" "+s.id()+" "+x+" "+z+"\n"));
    }
    public static void end(){
        var b=events.get(); if(b!=null){streams.add(b.append("E\n").toString());events.remove();}
        source.remove(); last.remove();pending.remove();
    }
    public static void draw(int value,int bits,Object rng){
        var b=events.get(); if(b!=null && rng==salt.get().rng()) b.append("R ").append(bits).append(' ').append(Integer.toUnsignedLong(value)).append('\n');
    }
    static String xyz(BlockPos p){return p.getX()+" "+p.getY()+" "+p.getZ();}
    public static void origin(FeaturePlaceContext<?> c){
        var b=events.get(); if(b!=null)b.append("P ").append(xyz(c.origin())).append('\n');
    }
    public static void geometry(){var b=events.get();if(b!=null)b.append("G\n");}
    public static void visit(WorldGenLevel world,BlockPos p){
        if(source.get()==null)return;
        last.set(p); // consumed before vanilla moves this mutable position
        var b=events.get();if(b==null)return;
        var s=world.getBlockState(p);
        boolean ore=s.is(BlockTags.STONE_ORE_REPLACEABLES)||s.is(BlockTags.DEEPSLATE_ORE_REPLACEABLES);
        boolean air=false;
        for(var dir:Direction.values())if(world.getBlockState(p.relative(dir)).isAir()){air=true;break;}
        b.append("V ").append(xyz(p)).append(' ').append(ore?1:0).append(' ').append(air?1:0).append('\n');
    }
    public static void oreWrite(){
        var s=source.get(); if(s!=null && s.id()!=1)write(last.get(),s);
    }
    static void write(BlockPos p,Source s){
        writes.put(p.immutable(),s);
        var b=events.get();if(b!=null)b.append("W ").append(xyz(p)).append('\n');
    }
    public static void fossil(BlockPos p,BlockState state){
        var s=source.get(); if(s!=null && s.id()==1 && state.is(Blocks.DEEPSLATE_DIAMOND_ORE))pending.set(p.immutable());
    }
    public static void fossilResult(boolean ok){
        var p=pending.get(); if(p!=null){if(ok)write(p,source.get());pending.remove();}
    }
    public static void premain(String opts,Instrumentation inst){inst.addTransformer(new Trace());}
    public byte[] transform(ClassLoader l,String n,Class<?> old,ProtectionDomain pd,byte[] bytes){
        String root="net/minecraft/world/level/levelgen/",pos="Lnet/minecraft/core/BlockPos;",world="Lnet/minecraft/world/level/WorldGenLevel;";
        boolean rng=n.equals(root+"WorldgenRandom"), placed=n.equals(root+"placement/PlacedFeature"), ore=n.equals(root+"feature/OreFeature"),
            fossil=n.equals(root+"feature/FossilFeature"),region=n.equals("net/minecraft/server/level/WorldGenRegion");
        if(!(rng||placed||ore||fossil||region))return null;
        var in=new ClassReader(bytes);var out=new ClassWriter(in,ClassWriter.COMPUTE_MAXS);
        in.accept(new ClassVisitor(Opcodes.ASM9,out){
            public MethodVisitor visitMethod(int a,String m,String d,String sig,String[] ex){
                var v=super.visitMethod(a,m,d,sig,ex);
                return new MethodVisitor(Opcodes.ASM9,v){
                    void call(String name,String desc){super.visitMethodInsn(Opcodes.INVOKESTATIC,"Trace",name,desc,false);}
                    public void visitCode(){
                        super.visitCode();
                        if(rng && m.equals("setFeatureSeed")){visitVarInsn(Opcodes.ALOAD,0);visitVarInsn(Opcodes.LLOAD,1);visitVarInsn(Opcodes.ILOAD,3);visitVarInsn(Opcodes.ILOAD,4);call("seed","(Ljava/lang/Object;JII)V");}
                        if(placed && m.equals("placeWithBiomeCheck")){visitVarInsn(Opcodes.ALOAD,3);visitVarInsn(Opcodes.ALOAD,4);call("begin","(Ljava/lang/Object;"+pos+")V");}
                        if((ore||fossil)&&m.equals("place")){visitVarInsn(Opcodes.ALOAD,1);call("origin","("+d.substring(1,d.indexOf(')'))+")V");}
                        if(ore && m.equals("doPlace"))call("geometry","()V");
                        if(region && m.equals("setBlock") && d.endsWith("II)Z")){visitVarInsn(Opcodes.ALOAD,1);visitVarInsn(Opcodes.ALOAD,2);call("fossil","("+pos+"Lnet/minecraft/world/level/block/state/BlockState;)V");}
                    }
                    public void visitMethodInsn(int op,String owner,String name,String desc,boolean iface){
                        if(ore && m.equals("doPlace") && name.equals("ensureCanWrite")){super.visitInsn(Opcodes.DUP2);call("visit","("+world+pos+")V");}
                        super.visitMethodInsn(op,owner,name,desc,iface);
                        if(ore && m.equals("doPlace") && name.equals("setBlockState"))call("oreWrite","()V");
                    }
                    public void visitInsn(int op){
                        if(op==Opcodes.IRETURN){
                            if(rng && m.equals("next")){super.visitInsn(Opcodes.DUP);visitVarInsn(Opcodes.ILOAD,1);visitVarInsn(Opcodes.ALOAD,0);call("draw","(IILjava/lang/Object;)V");}
                            if(placed && m.equals("placeWithBiomeCheck"))call("end","()V");
                            if(region && m.equals("setBlock")&&d.endsWith("II)Z")){super.visitInsn(Opcodes.DUP);call("fossilResult","(Z)V");}
                        }
                        super.visitInsn(op);
                    }
                };
            }
        },0);
        return out.toByteArray();
    }
}
