"""Bound peak memory by splitting the exact target-mean sum by upper difference."""
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
for k in map(int, sys.argv[1:]):
    top_count = 1 << k
    centers = (2*top_count-1)**2
    low_differences = (2 << (10-k))-1
    batch = max(1, min(top_count, 8_100_000//(centers*low_differences)))
    partial = root/f"ideal{k}_parts.jsonl"
    results = [json.loads(s) for s in partial.read_text().splitlines()] if partial.exists() else []
    cursor = 0
    for row in results:
        assert row["k"] == k and row["first_top"] == cursor < row["past_top"] <= top_count and row["disjoint"]
        cursor = row["past_top"]
    with partial.open("a", buffering=1) as f:
        while cursor < top_count:
            stop = min(top_count, cursor+batch)
            args = [root/"ideal_mean","64",str(k),root/"directions.txt",str(cursor),str(stop)]
            row = json.loads(subprocess.check_output(args))
            assert row["first_top"] == cursor and row["past_top"] == stop and row["disjoint"]
            results.append(row)
            print(json.dumps(row),file=f)
            cursor=stop
    total=dict(n=64,k=k,disjoint=True,leaf_denominator_power=results[0]["leaf_denominator_power"],
               ideal_numerator=sum(row["ideal_numerator"] for row in results),
               weighted_queries=sum(row["weighted_queries"] for row in results),
               events=sum(row["events"] for row in results),batches=len(results))
    (root/f"ideal{k}.json").write_text(json.dumps(total)+"\n")
    print(json.dumps(total),flush=True)
