import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.lang.reflect.*;
import net.minecraft.SharedConstants;
import net.minecraft.server.Bootstrap;
import net.minecraft.core.*;
import net.minecraft.world.level.*;
import net.minecraft.world.level.block.*;
import net.minecraft.world.level.block.entity.*;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.*;
import net.minecraft.world.level.levelgen.feature.*;
import net.minecraft.world.level.levelgen.feature.configurations.*;
import net.minecraft.util.valueproviders.BiasedToBottomInt;

public class Oracle {
    static void eq(int a,int b){if(a!=b)throw new AssertionError(a+" != "+b);}
    static int[] ints(String s){return Arrays.stream(s.split(",")).mapToInt(Integer::parseInt).toArray();}
    static final class Compared extends WorldgenRandom {
        final DataInputStream words=new DataInputStream(new BufferedInputStream(System.in,65536));
        Compared(){super(new XoroshiroRandomSource(0));}
        public int next(int bits){
            int actual=super.next(bits);
            try{eq((int)(words.readLong()>>>(64-bits)),actual);}
            catch(IOException e){throw new UncheckedIOException(e);}
            return actual;
        }
    }
    static final class Chamber implements InvocationHandler {
        final HashMap<BlockPos,BlockState> blocks=new HashMap<>();
        final HashMap<BlockPos,BlockEntity> entities=new HashMap<>();
        final WorldGenLevel world=(WorldGenLevel)Proxy.newProxyInstance(Oracle.class.getClassLoader(),new Class[]{WorldGenLevel.class},this);
        BlockState get(BlockPos p){return blocks.getOrDefault(p,Blocks.STONE.defaultBlockState());}
        public Object invoke(Object proxy,Method method,Object[] a) {
            return switch(method.getName()){
                case "getMinBuildHeight" -> -64;
                case "getBlockState" -> get((BlockPos)a[0]);
                case "isEmptyBlock" -> get((BlockPos)a[0]).isAir();
                case "getBlockEntity" -> entities.get((BlockPos)a[0]);
                case "setBlock" -> {
                    var p=((BlockPos)a[0]).immutable(); var state=(BlockState)a[1];
                    // Vanilla features_cannot_replace includes spawners and chests.
                    if(!get(p).is(Blocks.SPAWNER) && !get(p).is(Blocks.CHEST)){
                        blocks.put(p,state);
                        if(state.is(Blocks.SPAWNER)) entities.put(p,new SpawnerBlockEntity(p,state));
                        if(state.is(Blocks.CHEST)) entities.put(p,new ChestBlockEntity(p,state));
                    }
                    yield true;
                }
                default -> throw new UnsupportedOperationException(method.toString());
            };
        }
    }
    static void dungeon(String[] t,WorldgenRandom r) {
        var chamber=new Chamber();
        String[] positions=t[8].split("\\|");
        for(int i=0;i<4;i++){
            int[] a=ints(positions[i]);
            int x=r.nextInt(16),z=r.nextInt(16),y=r.nextInt(58)-58;
            eq(x,a[0]); eq(y,a[1]); eq(z,a[2]);
            if(i==0){
                var door=new BlockPos(x+a[3]+1,y,z);
                chamber.blocks.put(door,Blocks.CAVE_AIR.defaultBlockState());
                chamber.blocks.put(door.above(),Blocks.CAVE_AIR.defaultBlockState());
            }
            var p=new BlockPos(x,y,z);
            boolean placed=Feature.MONSTER_ROOM.place(new FeaturePlaceContext<>(Optional.empty(),chamber.world,null,r,p,NoneFeatureConfiguration.INSTANCE));
            if(placed!=(a[5]>=0))throw new AssertionError("room acceptance "+i);
            if(placed){
                var sp=(SpawnerBlockEntity)chamber.entities.get(p);
                var nbt=sp.saveWithoutMetadata(net.minecraft.core.RegistryAccess.EMPTY);
                var id=nbt.getCompound("SpawnData").getCompound("entity").getString("id");
                if(!id.equals(new String[]{"minecraft:skeleton","minecraft:zombie","minecraft:zombie","minecraft:spider"}[a[5]]))throw new AssertionError("mob "+id);
            }
        }
        eq((int)chamber.entities.values().stream().filter(e->e instanceof SpawnerBlockEntity).count(),Integer.parseInt(t[2]));
    }
    static int candidate(String line) {
        String[] a=line.split(" ");
        long w=Long.parseLong(a[1]),d=Long.parseLong(a[9]);
        int x0=Integer.parseInt(a[2])*16,z0=Integer.parseInt(a[3])*16;
        var chamber=new Chamber();
        int y=Integer.parseInt(a[5]);
        CarverScreen.carve(w,x0-4,x0+19,z0-4,z0+19,(wx,wz)->(dx,yy,dz)->{
            if(yy>=y-2 && yy<=y+4) chamber.blocks.put(new BlockPos(wx+dx,yy,wz+dz),Blocks.CAVE_AIR.defaultBlockState());
            return true;
        });
        var r=new WorldgenRandom(new XoroshiroRandomSource(0));
        r.setFeatureSeed(d,3,3);
        for(int i=0;i<4;i++){
            int x=x0+r.nextInt(16),z=z0+r.nextInt(16),yy=r.nextInt(58)-58;
            Feature.MONSTER_ROOM.place(new FeaturePlaceContext<>(Optional.empty(),chamber.world,null,r,new BlockPos(x,yy,z),NoneFeatureConfiguration.INSTANCE));
        }
        return (int)chamber.entities.values().stream().filter(e->e instanceof SpawnerBlockEntity).count();
    }
    static void verify(String name,String[] t,WorldgenRandom r){
        long d=Long.parseLong(t[0]),f=Long.parseLong(t[1]);
        int index=name.startsWith("cactus")?74:name.equals("fossil")?1:3,step=index==74?9:3;
        if((d&15)!=0 || f!=d+index+step*10000L) throw new AssertionError("seed");
        r.setFeatureSeed(d,index,step);
        int start=r.getCount();
        if(name.equals("dungeon")) dungeon(t,r);
        else{
            String[] parts=t[8].split("\\|");
            int[] a=ints(parts[0]);
            eq((int)(r.nextFloat()*0x1p24),a[0]);
            int x=r.nextInt(16),z=r.nextInt(16);
            if(name.equals("fossil")){
                eq(x,Integer.parseInt(t[3])); eq(z,Integer.parseInt(t[5])); eq(-64+r.nextInt(57),Integer.parseInt(t[4]));
                eq(Rotation.getRandom(r).ordinal(),a[1]); eq(r.nextInt(8),a[2]); eq(r.nextInt(10),a[3]);
                r.nextInt(1); int bone=0,diamonds=0;
                for(int i=0;i<121;i++) if(r.nextFloat()<=0.9F) bone++;
                eq(bone,a[4]); r.nextInt(1);
                for(int i=0;i<121;i++) if(r.nextFloat()<=0.1F) diamonds++;
                eq(diamonds,Integer.parseInt(t[2]));
            } else {
                eq(x,a[1]); eq(z,a[2]);
                var levels=new TreeMap<Integer,Integer>();
                for(int j=1;j<=10;j++){
                    a=ints(parts[j]);
                    eq(r.nextInt(8)-r.nextInt(8),a[0]); eq(r.nextInt(4)-r.nextInt(4),a[1]); eq(r.nextInt(8)-r.nextInt(8),a[2]);
                    if(a[3]>0){
                        eq(BiasedToBottomInt.of(1,3).sample(r),a[3]);
                        if(x+a[0]==Integer.parseInt(t[3]) && z+a[2]==Integer.parseInt(t[5])) levels.put(a[1],a[3]);
                    }
                }
                int base=Integer.parseInt(t[4]),top=base;
                while(levels.containsKey(top)) top+=levels.get(top);
                eq(top-base,Integer.parseInt(t[2]));
            }
        }
        eq(r.getCount()-start,Integer.parseInt(t[7]));
    }
    public static void main(String[] args) throws Exception {
        var out=System.out;var err=System.err;
        SharedConstants.tryDetectVersion();Bootstrap.bootStrap();System.setOut(out);System.setErr(err);
        var r=new WorldgenRandom(new XoroshiroRandomSource(0));
        if(args[0].equals("shortlist")){
            Screen.setup();
            try(var input=new BufferedReader(new InputStreamReader(System.in))){
                input.lines().forEach(line->{int n=candidate(line); if(n>=Integer.parseInt(args[1])) System.out.printf("%s %d%n",line,n);});
            }
            System.exit(0);
        }
        r=new Compared();
        for(String name:args){
            int n=0; long calls=0;
            try(var input=Files.newBufferedReader(Path.of("results",name+"_rolls.tsv"))){
                input.readLine();String line;
                while((line=input.readLine())!=null){
                    try{String[] t=line.split("\\t");verify(name,t,r);calls+=Integer.parseInt(t[7]);}
                    catch(Throwable e){throw new AssertionError(line,e);}
                    n++;
                }
            }
            System.out.printf("feature=%s verified=%d underlying_draws=%d%n",name,n,calls);
        }
        if(((Compared)r).words.read()!=-1)throw new AssertionError("surplus native draws");
        System.exit(0);
    }
}
