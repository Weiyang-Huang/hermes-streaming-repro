"""Check the OVO-Bench Judge set against HERMES's annotation file and the exclusion rules.

Usage (from the HERMES repo root, at commit 8d699b16a6bedb9086c1b39ec4253c6a1d1ce789):
  python /path/to/openrsi-harness/check_judge_set.py /path/to/openrsi-harness/data/ovobench

Checks that every Judge entry is copied verbatim from data/ovobench/ovobench_realtime_backeward.json,
that the set has 25 distinct questions per task, that no Judge video is used by the dev set, and that
no Judge question is in the public seed-0 subset (tools/make_subset.py --per-task 25 --seed 0 in
hermes-streaming-repro). It also prints how many questions per task remain eligible after the
exclusions.
"""
import collections
import json
import os
import random
import sys

SOURCE = "data/ovobench/ovobench_realtime_backeward.json"


def key(e):
    return json.dumps(e, sort_keys=True)


def seed0_subset(entries, per_task=25, seed=0):
    # same procedure as tools/make_subset.py
    by_task = collections.defaultdict(list)
    for e in entries:
        by_task[e.get("task", "unknown")].append(e)
    rng = random.Random(seed)
    out = []
    for task in sorted(by_task):
        out += rng.sample(by_task[task], min(per_task, len(by_task[task])))
    return out


def main(data_dir):
    src = json.load(open(SOURCE))
    dev = json.load(open(os.path.join(data_dir, "ovobench_dev108.json")))
    judge = json.load(open(os.path.join(data_dir, "ovobench_judge225.json")))
    src_keys = {key(e) for e in src}
    dev_videos = {e["video_path"] for e in dev}
    seed0_keys = {key(e) for e in seed0_subset(src)}

    eligible = collections.Counter(
        e["task"] for e in src if e["video_path"] not in dev_videos and key(e) not in seed0_keys)
    per_task = collections.Counter(e["task"] for e in judge)
    checks = {
        "every Judge entry is verbatim from the source": all(key(e) in src_keys for e in judge),
        "225 distinct entries": len({key(e) for e in judge}) == len(judge) == 225,
        "25 per task, 9 tasks": len(per_task) == 9 and set(per_task.values()) == {25},
        "no video shared with dev": not ({e["video_path"] for e in judge} & dev_videos),
        "no question shared with seed-0 subset": not ({key(e) for e in judge} & seed0_keys),
        "every Judge entry is eligible": all(
            e["video_path"] not in dev_videos and key(e) not in seed0_keys for e in judge),
    }
    print("eligible per task after exclusions:", dict(sorted(eligible.items())))
    print("Judge videos:", len({e["video_path"] for e in judge}))
    for name, ok in checks.items():
        print("PASS" if ok else "FAIL", name)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/ovobench")
