"""Build the wave's native affine-section oracle from the checked-in shared source."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent

def build():
    sys.path.insert(0,str(HERE.parent/'xsetseed_astra_w21_highruns'))
    from build_native import source
    scratch=HERE/'tmp';scratch.mkdir(exist_ok=True)
    old='(ix.seen&mask(h+c))!=mask(h+c)';new='((ix.seen>>h)&mask(c))!=mask(c)'
    code=source();assert code.count(old)==1
    with TemporaryDirectory(dir=scratch) as name:
        path=Path(name)
        # The caller proves visibility of separated multiplier digits before dispatch.
        (path/'native.cpp').write_text(code.replace(old,new))
        subprocess.run(['g++','-std=c++20','-O3',str(path/'native.cpp'),'-o',str(path/'native')],
                       env={**os.environ,'TMPDIR':name},check=True)
        os.replace(path/'native',scratch/'native')

if __name__=='__main__':build()
