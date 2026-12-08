"""Exact support-pattern obstruction for two nonzeros per endpoint over the reals."""
from itertools import combinations

def masks(r):
    full = (1 << r) - 1
    return [d for d in range(1 << r) if d & 1 and not ((full ^ d) & ((full ^ d) >> 1))]

def traces(rows, r):
    good = set(masks(r))
    return {sum(((x ^ y) in good) << i for i,x in enumerate(rows)) for y in range(1 << r)}

def feasible(targets, size):
    # Private padding makes every left support a pair of distinct features.
    # Directions on an identical pair are partitioned into projective classes.
    required=[{z & ((1 << d)-1) for z in targets} for d in range(size+1)]
    def search(groups, next_label, depth):
        touched = [0] * next_label
        for (a,b), classes in groups.items():
            both = sum(classes)
            touched[a] |= both
            touched[b] |= both
        possible = {0, *touched}
        for a,b in combinations(range(next_label), 2):
            union = touched[a] | touched[b]
            possible.add(union)
            for erased in groups.get((a,b), ()):
                possible.add(union ^ erased)
        if not required[depth] <= possible:
            return False
        if depth == size:
            return True
        bit = 1 << depth
        for a,b in combinations(range(next_label+2), 2):
            if b == next_label+1 and a != next_label:
                continue
            key = (a,b)
            classes = groups.get(key, ())
            # Choose an existing direction or a fresh one.
            for i in range(len(classes)+1):
                new = list(classes)
                if i == len(classes):
                    new.append(bit)
                else:
                    new[i] |= bit
                if search({**groups,key:tuple(new)}, max(b+1,next_label), depth+1):
                    return True
        return False
    return search({},0,0)

def main():
    assert feasible(set(range(16)),4) and not feasible(set(range(32)),5)
    for r in range(3,13):
        f=len(masks(r))
        rows=list(range(0,1<<r,2)) if r<5 else [14,18,16,4,10,28]
        t=traces(rows,r)
        result=feasible(t,len(rows))
        assert result==(r<=4)
        print(r,f,8*f,1<<r,result)
    rows=[9,7,8,15,3,2]
    t={sum(((x&3)!=(y&3) and (x>>2)!=(y>>2))<<j for j,x in enumerate(rows)) for y in range(16)}
    assert not feasible(t,len(rows))
    print("crown tensor square",sorted(t))

if __name__=='__main__': main()
