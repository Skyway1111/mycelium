import java.lang.instrument.*;
import java.security.ProtectionDomain;
import java.util.concurrent.ConcurrentHashMap;
import net.minecraft.core.BlockPos;
import net.neoforged.art.relocated.org.objectweb.asm.*;

// Observe the existing return value and origin; no RNG or block writes.
public class PlacementTrace implements ClassFileTransformer {
    static final ConcurrentHashMap<BlockPos, Boolean> results = new ConcurrentHashMap<>();
    public static void premain(String options, Instrumentation instrumentation) {
        instrumentation.addTransformer(new PlacementTrace());
    }
    private static final ThreadLocal<BlockPos> current = new ThreadLocal<>();
    public static void begin(BlockPos origin) {
        current.set(origin.immutable());
    }
    public static void record(boolean placed) {
        results.put(current.get(), placed);
        current.remove();
    }
    public byte[] transform(ClassLoader loader, String name, Class<?> oldClass,
                            ProtectionDomain domain, byte[] bytes) {
        String feature = "net/minecraft/world/level/levelgen/feature/";
        if (!(feature + "GeodeFeature").equals(name)) return null;
        ClassReader input = new ClassReader(bytes);
        ClassWriter output = new ClassWriter(input, ClassWriter.COMPUTE_MAXS);
        input.accept(new ClassVisitor(Opcodes.ASM9, output) {
            public MethodVisitor visitMethod(int access, String method, String desc, String sig, String[] ex) {
                var mv = super.visitMethod(access, method, desc, sig, ex);
                if (!method.equals("place") || !desc.equals("(L" + feature + "FeaturePlaceContext;)Z")) return mv;
                return new MethodVisitor(Opcodes.ASM9, mv) {
                    public void visitCode() {
                        super.visitCode();
                        super.visitVarInsn(Opcodes.ALOAD, 1);
                        super.visitMethodInsn(Opcodes.INVOKEVIRTUAL, feature + "FeaturePlaceContext",
                            "origin", "()Lnet/minecraft/core/BlockPos;", false);
                        super.visitMethodInsn(Opcodes.INVOKESTATIC, "PlacementTrace", "begin",
                            "(Lnet/minecraft/core/BlockPos;)V", false);
                    }
                    public void visitInsn(int op) {
                        if (op == Opcodes.IRETURN) {
                            super.visitInsn(Opcodes.DUP);
                            super.visitMethodInsn(Opcodes.INVOKESTATIC, "PlacementTrace", "record",
                                "(Z)V", false);
                        }
                        super.visitInsn(op);
                    }
                };
            }
        }, 0);
        return output.toByteArray();
    }
}
