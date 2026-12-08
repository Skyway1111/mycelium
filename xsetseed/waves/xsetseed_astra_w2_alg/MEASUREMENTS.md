# Exact native solver event counts

Each CP-SAT cell gives branches / conflicts. HiGHS cells give the sum of branch-and-bound nodes across seed-blocking solves. Counts marked † come from a censored run. For fits we used complete widths only. For a censored initial run, the table uses a longer rerun when available. Solver versions and full-precision times are recorded in the raw files. [Data](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_w2_alg/data)

| Solver | Rounds | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|
| cp-word | 2 | 10,782 / 1,691 | 27,019 / 5,173 | 372,881 / 21,439 | 2,262,152† / 63,163† | 988,734† / 25,060† | 101,783† / 39,290† |
| cp-word | 1 | 13,022 / 1,608 | 30,717 / 5,667 | 292,605 / 20,394 | 807,891 / 89,889 | 255,699† / 38,119† | 185,393† / 33,432† |
| cp-hybrid | 2 | 5,699 / 1,569 | 99,927 / 9,423 | 210,390 / 21,357 | 785,389 / 112,931 | 1,132,149† / 49,955† | 227,075† / 42,866† |
| cp-hybrid | 1 | 6,464 / 1,518 | 25,901 / 5,239 | 122,761 / 21,587 | 1,300,946 / 89,717 | 253,621† / 47,460† | 233,521† / 54,149† |
| cp-seed | 2 | 2,639 / 1,022 | 6,461 / 4,094 | 19,969 / 16,381 | 70,595 / 65,532 | 267,705 / 262,142 | 1,055,364 / 1,048,574 |
| cp-seed | 1 | 1,970 / 1,022 | 5,965 / 4,092 | 19,489 / 16,379 | 68,324 / 65,533 | 266,077 / 262,140 | 1,052,758 / 1,048,573 |
| highs | 2 | 27,529 | 53,882 | 22,674† | 21,710† | 19,099† | 15,094† |
| highs | 1 | 26,521 | 67,275 | 34,028† | 37,519† | 24,397† | 20,062† |

The 8-bit HiGHS two- and one-round runs used 1,139 and 1,440 nodes respectively.

## Complete-enumeration fits

| Solver | Rounds | Complete widths | Wall | Branches or nodes | Conflicts |
|---|---|---|---|---|---|
| bitwuzla | 2 | 10,12,14,16,18,20 | 1.1789 | — | — |
| bitwuzla | 1 | 10,12,14,16,18,20 | 1.08184 | — | — |
| z3 | 2 | 10,12,14,16 | 1.31497 | — | — |
| z3 | 1 | 10,12,14,16,18 | 1.1571 | — | — |
| cp-word | 2 | 10,12,14 | 1.53244 | 1.278 | 0.91607 |
| cp-word | 1 | 10,12,14,16 | 1.34375 | 1.05586 | 0.9631 |
| cp-hybrid | 2 | 10,12,14,16 | 1.33349 | 1.11969 | 0.98444 |
| cp-hybrid | 1 | 10,12,14,16 | 1.4781 | 1.26018 | 0.98491 |
| cp-seed | 2 | 10,12,14,16,18,20 | 1.06063 | 0.87368 | 1.00023 |
| cp-seed | 1 | 10,12,14,16,18,20 | 1.04266 | 0.90794 | 1.00027 |
| highs | 2 | 8,10,12 | 1.37434 | 1.39099 | — |
| highs | 1 | 8,10,12 | 1.27976 | 1.38648 | — |

## Z3 first-check events

Statistics on the first check cover the search for one model. The subsequent incremental checks can reset the counter scope. All per-check dictionaries are preserved in the raw results.

| Rounds | Widths | First-check conflicts | First-check decisions | Conflict slope | Decision slope |
|---|---|---|---|---|---|
| 2 | 10,12,14,16 | 1061,6965,331,67629 | 1162,9224,516,116545 | 0.67936 | 0.78922 |
| 1 | 10,12,14,16,18 | 694,3100,468,37453,56592 | 723,3748,572,64637,91293 | 0.81469 | 0.90344 |

## Word-SMT replication through 16 bits

Cells give median complete seconds over trials 0, 1 and 2. These values are separate from the matched trial-zero tables. [Instances and results](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_w2_alg/data)

| Bits | Bitwuzla two | Bitwuzla one | Z3 two | Z3 one |
|---|---|---|---|---|
| 10 | 0.0585 | 0.0322 | 0.0641 | 0.0485 |
| 12 | 0.2170 | 0.1224 | 0.4053 | 0.1263 |
| 14 | 1.1279 | 0.5519 | 2.3094 | 0.7632 |
| 16 | 4.9541 | 1.4863 | 15.6170 | 3.9703 |
