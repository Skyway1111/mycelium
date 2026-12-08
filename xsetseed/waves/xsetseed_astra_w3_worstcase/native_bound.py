"""Word-RAM upper bound for the unrolled scalar paired scanner."""
import json
G=0x9e3779b97f4a7c15
counts={0:1,1:0}
for i in range(63):
    g=G>>i&1; nxt={0:0,1:0}
    for c,count in counts.items():
        if i in (3,33) and c!=g:continue
        for bit in (0,1):nxt[(bit+g+c)>>1]+=count
    counts=nxt
B=1<<63; H=sum(counts.values())
# A lookup of one byte costs shift, AND, address addition, fetch, XOR.
# The first accumulator XOR is charged too. Arguments to unrolled macros are registers.
# Base mix costs two shifts, two XORs and two multiplies.
# The mate code computes (w>>36)&1, table address+load, add, XOR, and four byte lookups.
base_and_projection=6+8*5
mate_projection=6+4*5+1  # last XOR restores the base syndrome
shared=144
# 1 right addition, 92 for the two full base syndromes, 27 for the left mate,
# 1 to form the mate seed, 4 for the compatibility test, 6 for the two solution
# tests, 3 loop operations, 4 for up to two 128-bit counter increments, 1 jump.
# The remaining five operations cover register initialization/bookkeeping.
# good arm uses mate projection; bad arm adds G and recomputes the full right syndrome.
total=100000+B*shared+H*mate_projection+(B-H)*(1+base_and_projection)
if __name__=='__main__':
    print(json.dumps(dict(bases=B,good=H,bad=B-H,shared_per_pair=shared,good_arm=mate_projection,
          bad_arm=1+base_and_projection,scalar_work_at_most=total,setup_allowance=100000,
          comparisons_at_most=2*B,listing_extra_per_solution=3)))
