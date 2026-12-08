from bench import run
cases={
 (17,0): ['hiX','hiFastX','hiXStrip','hiLinX','hiXTile5','wave1','native'],
 (0,17): ['hiZ','hiFastZ','hiZStrip','hiLinZ','hiZTile5','wave1','native'],
 (5,256): ['hiExactFast','hiFastPerm32','hiFloorFast','hiTile5Reg','wave1','native'],
 (42,-18): ['hiExactFast','hiFastPerm32','hiFloorFast','hiTile5Reg','wave1','native'],
 (-135789,51233): ['hiExact','hiExactFast','hiFloorFast','hiExactStrip','hiFloorTile5','wave1','native'],
 (-512,1024): ['hiMid','hiFloorMid','hiStrip256u32','hiTile5Reg','wave1','native'],
 (1048576,0): ['hiLinX','hiTile5Reg','hiXTile5','early','wave1','native']
}
for (x,z),methods in cases.items():
    run(f'coord-tune-{x}-{z}',[(x,z)],methods,2)
