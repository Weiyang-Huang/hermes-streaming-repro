"""Add the OVO-Bench dev (108 Q) and devmini (18 Q) sets to HERMES's run_infer.py (run from the HERMES repo root). Idempotent."""
p = "video_qa/run_infer.py"
s = open(p).read()
if '"ovobench_dev"' in s:
    print("already added"); raise SystemExit
anchor = '    "streamingbench": {\n'
assert s.count(anchor) == 1
block = ""
for name, f in [("ovobench_dev", "ovobench_dev108.json"), ("ovobench_devmini", "ovobench_devmini18.json")]:
    block += (f'    "{name}": {{\n        "streaming": True,\n        "anno_path": "data/ovobench/{f}",\n'
              '        "eval_cmds": [\n            "python eval/eval_multiple_choice.py general --results_path {results_path}",\n'
              '        ],\n    },\n')
open(p, "w").write(s.replace(anchor, block + anchor))
