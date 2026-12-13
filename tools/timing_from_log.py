"""Per-question wall time and accuracy by task, from a HERMES run log and its results.csv.

HERMES prints tqdm progress per GPU process ("k/N [mm:ss"). The time between
consecutive steps is the time spent on one question (encoding, compression, answer).
Usage: python tools/timing_from_log.py RUN.log results.csv N0 [N1 ...]
  N0, N1, ...: number of questions in each GPU chunk, in chunk order (results.csv order).
"""
import csv
import re
import sys
from collections import defaultdict

log, results, sizes = open(sys.argv[1]).read(), sys.argv[2], [int(x) for x in sys.argv[3:]]


def secs(t):
    s = 0
    for x in t.split(":"):
        s = s * 60 + int(x)
    return s


times = []
for n in sizes:
    first = {}
    for m in re.finditer(r"(\d+)/" + str(n) + r" \[([0-9:]+)", log):
        first.setdefault(int(m.group(1)), secs(m.group(2)))
    times += [first[i + 1] - first[i] for i in range(n)]

rows = list(csv.DictReader(open(results)))
assert len(rows) == len(times), f"{len(rows)} result rows vs {len(times)} timed questions"
by_task = defaultdict(list)
for r, t in zip(rows, times):
    by_task[r["task"]].append((t, float(r["qa_acc"])))
print("| task | n | accuracy % | mean s/question | max s |")
print("|---|---|---|---|---|")
for task, v in sorted(by_task.items()):
    ts = [x[0] for x in v]
    print(f"| {task} | {len(v)} | {sum(x[1] for x in v) / len(v):.1f} | {sum(ts) / len(ts):.0f} | {max(ts)} |")
print(f"\nall: {len(times)} questions, {sum(times) / 60:.0f} GPU-minutes, {sum(times) / len(times):.0f} s/question")
