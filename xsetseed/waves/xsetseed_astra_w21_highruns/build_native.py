"""Build the previous three-run verifier with storage for an additional reciprocal axis."""
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
WAVES=HERE.parent


def source():
    w20=WAVES/'xsetseed_astra_w20_universal_stride'
    w19=WAVES/'xsetseed_astra_w19_rectjoin'
    w3=WAVES/'xsetseed_astra_w3_lll'
    code=(w3/'solver.cpp').read_text()
    def replace(s,a,b):
        assert s.count(a)==1, a
        return s.replace(a,b)
    code=replace(code,'using Vec=std::array<U,3>;','using Vec=std::array<U,4>;')
    code=replace(code,'#include "../xsetseed_astra_w2_invgraph/common.hpp"',
                 '#include "'+str(WAVES/'xsetseed_astra_w2_invgraph/common.hpp')+'"')
    join=replace((w19/'join.cpp').read_text(),'#include "../xsetseed_astra_w3_lll/solver.cpp"',code)
    join=replace(join,"<<found.size()<<'\\n';","<<found.size()<<'\\n';return 0;")
    physical=replace((w20/'physical.cpp').read_text(),'#include "../xsetseed_astra_w19_rectjoin/join.cpp"',join)
    physical=replace(physical,'axes<1||axes>3','axes<1||axes>4')
    return replace(physical,'for(int i=0;i<count;++i)passes.push_back(read_index(in,n,g,G));',
                   'for(int i=0;i<count;++i){int cut;in>>cut;if(cut<g||cut>=n)throw std::runtime_error("invalid pass cut");passes.push_back(read_index(in,n,cut,G));}')


if __name__=='__main__':
    with TemporaryDirectory(dir=HERE) as tmp:
        src=Path(tmp)/'native.cpp'
        src.write_text(source())
        subprocess.run(['g++','-O3','-std=c++20',str(src),'-o',str(Path(tmp)/'native')],check=True,
                       env={**os.environ,'TMPDIR':tmp})
        (Path(tmp)/'native').replace(HERE/'native')
