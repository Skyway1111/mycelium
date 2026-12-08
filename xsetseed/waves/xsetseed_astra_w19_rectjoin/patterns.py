"""Pack or query the exhaustive table. A bit indexes the ordered pair (first, second)."""
from argparse import ArgumentParser
from csv import reader
from pathlib import Path
from subprocess import PIPE,Popen
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE=Path(__file__).resolve().parent
FILE=HERE/'patterns.zip'


def build():
    with ZipFile(FILE,'w') as out:
        for L in range(2,13):
            size=1<<L
            tables=[bytearray(size*size//8) for _ in range(2)]
            with Popen([str(HERE/'minrows'),'--list',str(L)],stdout=PIPE,text=True) as child:
                rows=reader(child.stdout);next(rows)
                for first,second,degree,direct,sub in rows:
                    index=(int(first)<<L)|int(second)
                    byte,bit=divmod(index,8)
                    tables[0][byte] |= 1<<bit
                    if int(direct):tables[1][byte] |= 1<<bit
            if child.returncode:raise RuntimeError('pattern enumeration failed')
            for name,table in zip(('union','marker'),tables):
                info=ZipInfo(f'{name}-{L}.bits')
                out.writestr(info,table,compress_type=ZIP_DEFLATED,compresslevel=9)


def query(L,first,second):
    if not 2<=L<=12 or not (0<=first<1<<L and 0<=second<1<<L):
        raise ValueError('specify two stride words of width 2..12')
    byte,bit=divmod((first<<L)|second,8)
    with ZipFile(FILE) as data:
        for name in ('union','marker'):
            print(name,bool(data.read(f'{name}-{L}.bits')[byte]&(1<<bit)))


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--build',action='store_true')
    cli.add_argument('words',nargs='*',type=lambda x:int(x,0))
    opts=cli.parse_args()
    if opts.build:build()
    elif len(opts.words)!=3:cli.error('give L first second or --build')
    else:query(*opts.words)
