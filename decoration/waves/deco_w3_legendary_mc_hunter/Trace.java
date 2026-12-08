import java.lang.instrument.*;
import java.security.ProtectionDomain;
import java.util.*;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.WorldgenRandom;
import net.minecraft.world.level.levelgen.feature.FeaturePlaceContext;
import net.neoforged.art.relocated.org.objectweb.asm.*;

public class Trace implements ClassFileTransformer {
    static volatile long target;
    static volatile int salt;
    static final ThreadLocal<Object> selected=new ThreadLocal<>();
    static final List<String> draws=Collections.synchronizedList(new ArrayList<>());
    static final Map<BlockPos,Boolean> origins=Collections.synchronizedMap(new LinkedHashMap<>());
    static final Map<BlockPos,String> writes=Collections.synchronizedMap(new LinkedHashMap<>());
    static void reset(long d,int s) { target=d; salt=s; draws.clear(); origins.clear(); writes.clear(); }
    public static void seed(Object rng,long d,int index,int step) {
        if (d==target && index+10000*step==salt) selected.set(rng);
        else selected.remove();
    }
    static final ThreadLocal<Object> active=new ThreadLocal<>();
    public static void beginPlacement(Object rng){ if(selected.get()==rng) active.set(rng); }
    public static void endPlacement(){ active.remove(); }
    static final ThreadLocal<Integer> width=new ThreadLocal<>();
    static final ThreadLocal<BlockPos> origin=new ThreadLocal<>();
    public static void next(int bits,Object rng) { if(active.get()==rng) width.set(bits); }
    public static void draw(int v) {
        var bits=width.get();
        if(bits!=null){ draws.add(bits+":"+Integer.toUnsignedString(v)); width.remove(); }
    }
    public static void enter(FeaturePlaceContext<?> c) {
        if(active.get()==c.random()) origin.set(c.origin().immutable());
    }
    public static void result(boolean placed) {
        var p=origin.get();
        if(p!=null){ origins.put(p,placed); origin.remove(); }
    }
    record Write(BlockPos pos,String type){}
    static final ThreadLocal<Write> pending=new ThreadLocal<>();
    public static void write(BlockPos p,BlockState s) {
        if(origin.get()==null) return;
        String type=s.is(Blocks.BONE_BLOCK)?"bone":s.is(Blocks.DEEPSLATE_DIAMOND_ORE)?"diamond":
            s.is(Blocks.CACTUS)?"cactus":s.is(Blocks.SPAWNER)?"spawner":null;
        if(type!=null) pending.set(new Write(p.immutable(),type));
    }
    public static void wrote(boolean placed) {
        var w=pending.get();
        if(w!=null){ if(placed) writes.put(w.pos,w.type); pending.remove(); }
    }
    public static void premain(String opts,Instrumentation inst) { inst.addTransformer(new Trace()); }
    public byte[] transform(ClassLoader l,String n,Class<?> old,ProtectionDomain pd,byte[] bytes) {
        String root="net/minecraft/world/level/levelgen/",ctx="L"+root+"feature/FeaturePlaceContext;";
        boolean rng=n.equals(root+"WorldgenRandom"), region=n.equals("net/minecraft/server/level/WorldGenRegion");
        boolean placedFeature=n.equals(root+"placement/PlacedFeature");
        if(!placedFeature && !rng && !region && !List.of("MonsterRoomFeature","RandomPatchFeature","FossilFeature")
            .stream().anyMatch(c->n.equals(root+"feature/"+c))) return null;
        var in=new ClassReader(bytes);
        var out=new ClassWriter(in,ClassWriter.COMPUTE_MAXS);
        in.accept(new ClassVisitor(Opcodes.ASM9,out) {
            public MethodVisitor visitMethod(int a,String method,String desc,String sig,String[] ex){
                var v=super.visitMethod(a,method,desc,sig,ex);
                boolean seed=rng && method.equals("setFeatureSeed") && desc.equals("(JII)V");
                boolean next=rng && method.equals("next") && desc.equals("(I)I");
                boolean write=region && method.equals("setBlock") && desc.equals("(Lnet/minecraft/core/BlockPos;Lnet/minecraft/world/level/block/state/BlockState;II)Z");
                boolean biome=placedFeature && method.equals("placeWithBiomeCheck");
                boolean place=method.equals("place") && desc.equals("("+ctx+")Z");
                if(!seed && !next && !write && !place && !biome) return v;
                return new MethodVisitor(Opcodes.ASM9,v){
                    public void visitCode() {
                        super.visitCode();
                        if(biome){
                            visitVarInsn(Opcodes.ALOAD,3);
                            visitMethodInsn(Opcodes.INVOKESTATIC,"Trace","beginPlacement","(Ljava/lang/Object;)V",false);
                        } else if(seed){
                            visitVarInsn(Opcodes.ALOAD,0); visitVarInsn(Opcodes.LLOAD,1);
                            visitVarInsn(Opcodes.ILOAD,3); visitVarInsn(Opcodes.ILOAD,4);
                            visitMethodInsn(Opcodes.INVOKESTATIC,"Trace","seed","(Ljava/lang/Object;JII)V",false);
                        } else if(next){
                            visitVarInsn(Opcodes.ILOAD,1); visitVarInsn(Opcodes.ALOAD,0);
                            visitMethodInsn(Opcodes.INVOKESTATIC,"Trace","next","(ILjava/lang/Object;)V",false);
                        } else if(place){
                            visitVarInsn(Opcodes.ALOAD,1);
                            visitMethodInsn(Opcodes.INVOKESTATIC,"Trace","enter","("+ctx+")V",false);
                        } else if(write){
                            visitVarInsn(Opcodes.ALOAD,1); visitVarInsn(Opcodes.ALOAD,2);
                            visitMethodInsn(Opcodes.INVOKESTATIC,"Trace","write","(Lnet/minecraft/core/BlockPos;Lnet/minecraft/world/level/block/state/BlockState;)V",false);
                        }
                    }
                    public void visitInsn(int op) {
                        if(op==Opcodes.IRETURN && biome) visitMethodInsn(Opcodes.INVOKESTATIC,"Trace","endPlacement","()V",false);
                        if(op==Opcodes.IRETURN && (next || place || write)){
                            super.visitInsn(Opcodes.DUP);
                            visitMethodInsn(Opcodes.INVOKESTATIC,"Trace",next?"draw":write?"wrote":"result",next?"(I)V":"(Z)V",false);
                        }
                        super.visitInsn(op);
                    }
                };
            }
        },0);
        return out.toByteArray();
    }
}
