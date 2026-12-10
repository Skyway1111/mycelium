import sys
from model import dense,project,pair
for width in map(int,sys.argv[1:]):
    rows,s=dense(width,0)
    x,y=pair(s,width)[-2:]
    print(width,project(x|y<<width,rows),*rows)
