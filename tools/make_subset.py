"""Write a stratified subset of a HERMES annotation file: N questions per task, fixed seed.

Usage: python tools/make_subset.py IN.json OUT.json [--per-task 25] [--seed 0]
Entries are sampled per task with random.Random(seed).sample, tasks in sorted order.
"""
import argparse
import json
import random
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("out")
ap.add_argument("--per-task", type=int, default=25)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

entries = json.load(open(a.inp))
by_task = defaultdict(list)
for e in entries:
    by_task[e.get("task", "unknown")].append(e)
rng = random.Random(a.seed)
subset = []
for task in sorted(by_task):
    subset += rng.sample(by_task[task], min(a.per_task, len(by_task[task])))
json.dump(subset, open(a.out, "w"), ensure_ascii=False)
print("available per task:", {t: len(v) for t, v in sorted(by_task.items())})
print(f"wrote {len(subset)} entries ({a.per_task} per task, seed {a.seed}) to {a.out}")
