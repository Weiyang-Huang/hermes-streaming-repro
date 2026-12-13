"""Point HERMES annotation files at the videos actually downloaded on this machine.

HERMES ships annotations whose video paths start with /data/<bench>/videos/.
This rewrites them to the extracted files (matched by the path tail, then by file
name), drops entries whose video is missing, and keeps the original as *.orig.json.
Usage: python fix_annotations.py /path/to/HERMES
"""
import json
import os
import re
import sys
from collections import defaultdict

root = sys.argv[1]
BENCHES = {
    "ovobench": "data/ovobench/ovobench_realtime_backeward.json",
    "streamingbench": "data/streamingbench/streamingbench_realtime.json",
}

for bench, rel in BENCHES.items():
    anno_path = os.path.join(root, rel)
    orig_path = anno_path.replace(".json", ".orig.json")
    if not os.path.exists(orig_path):
        os.replace(anno_path, orig_path)
    entries = json.load(open(orig_path))

    video_root = os.path.join(root, "data", bench, "videos")
    by_tail, by_name = {}, defaultdict(list)
    for dirpath, dirs, files in os.walk(video_root):
        dirs[:] = [d for d in dirs if d != "__MACOSX"]
        for name in files:
            if name.startswith("._"):
                continue
            if name.lower().endswith((".mp4", ".mkv", ".webm", ".avi", ".mov")):
                full = os.path.join(dirpath, name)
                parts = os.path.relpath(full, video_root).split(os.sep)
                for k in range(1, len(parts) + 1):
                    by_tail.setdefault("/".join(parts[-k:]), full)
                by_name[name].append(full)

    kept, missing = [], 0
    for e in entries:
        tail = e["video_path"].split("/videos/", 1)[-1]
        hit = by_tail.get(tail)
        if hit is None:
            cands = by_name.get(os.path.basename(tail), [])
            hit = cands[0] if len(cands) == 1 else None
        if hit is None:
            # StreamingBench zips store sample_N_real.mp4 as sample_N/video.mp4
            m = re.match(r"(sample_\d+)_real\.mp4$", os.path.basename(tail))
            if m:
                hit = by_tail.get(f"{m.group(1)}/video.mp4")
        if hit is None:
            missing += 1
            continue
        e = dict(e, video_path=hit)
        kept.append(e)

    json.dump(kept, open(anno_path, "w"), ensure_ascii=False)
    n_q = sum(len(e["conversations"]) for e in kept)
    print(f"{bench}: kept {len(kept)} videos / {n_q} questions, missing {missing} videos "
          f"(found {sum(len(v) for v in by_name.values())} video files)")
