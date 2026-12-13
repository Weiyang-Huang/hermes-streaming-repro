# Selection-only policy harness for HERMES

A guarded interface for studying KV-cache **token selection** in
[HERMES](https://github.com/haowei-freesky/HERMES) at commit
`8d699b16a6bedb9086c1b39ec4253c6a1d1ce789` (Qwen2.5-VL-7B-Instruct, fp16, 0.5 fps,
`kv_size` 6000). It is the starting point of an OpenRSI-Index task proposal.

HERMES's own token scoring is moved, unchanged, into one editable file. A frozen guard
checks every compression and aborts the run if the cache holds anything other than
original KV entries plus HERMES's unchanged mean-summary slot.

## Files

| Path | Role |
|---|---|
| `inference/memory_policy.py` | **Editable.** `select_keep_indices(ctx)` returns, for each layer, the indices of the original KV entries to keep. The default is HERMES's scoring (pseudo-question attention, recency weighting, cross-layer smoothing, uniform per-layer budget), moved here verbatim. |
| `inference/policy_guard.py` | **Frozen.** Loads the policy and enforces the three checks below. |
| `apply_policy_guard.py` | Wires the guard into `inference/qwenvl_hermes.py` (5 changed lines; keeps a `.prepatch` backup). |
| `add_dev_configs.py` | Adds the `ovobench_dev` and `ovobench_devmini` datasets to `video_qa/run_infer.py`. |
| `data/ovobench/ovobench_dev108.json` | OVO-Bench real-time + backward-tracing dev set: 12 questions per task, 9 tasks, 108 questions. Entries are copied verbatim from HERMES's `data/ovobench/ovobench_realtime_backeward.json`. |
| `data/ovobench/ovobench_devmini18.json` | 2 questions per task (18 questions), for quick smoke tests. |
| `test_policy_guard.py` | CPU tests: the default policy passes; cheating policies and synthesized caches are rejected. |

## The guard

1. **Static check** of `memory_policy.py`: imports only from `torch`, `math`, `numpy`;
   no `exec`, `eval`, `open`, `getattr`/`setattr`, `global`/`nonlocal`, private
   attributes or attribute assignment; no `Parameter`, `optim`, `backward` or other
   training or file-loading APIs.
2. **Index check**: one 1-D integer index list per layer, strictly increasing, in range,
   text prefix kept, and the total number of cache entries over all layers within
   `num_layers × (text prefix + kv_size)`. The budget can be split unevenly across layers.
3. **Cache check** after every compression: kept V rows are bit-identical to the chosen
   original rows. K rows are bit-identical wherever the position is unchanged (HERMES
   re-rotates K when it compacts positions). The only extra row allowed is the
   mean-summary slot on long-term layers, which must equal the mean of the evicted rows.

`ctx` exposes the three pseudo-question attention maps, copies of each layer's K, V and
position ids, the layer groups, the current layer lengths and the total budget. Pseudo-
question generation, cache cropping, position re-indexing and the summary slot stay in
frozen HERMES code.

Besides wiring in the guard, the patch changes one thing: compression triggers when
*any* layer exceeds `kv_size`, rather than only when layer 0 does. Under the default
policy all layers have the same length, so behaviour is unchanged.

## Setup

From a HERMES checkout at the commit above, prepared as in the main README of this
repository:

```bash
cp -r /path/to/openrsi-harness/inference/. inference/
cp /path/to/openrsi-harness/data/ovobench/*.json data/ovobench/
python /path/to/openrsi-harness/apply_policy_guard.py
python /path/to/openrsi-harness/add_dev_configs.py
python /path/to/openrsi-harness/test_policy_guard.py
python video_qa/run_infer.py --num_chunks 2 --model qwen2.5_vl_7b --dataset ovobench_dev \
  --sample_fps 0.5 --kv_size 6000
```

If you use `tools/fix_annotations.py` from this repository, apply it to the two dev files
as well, so their video paths point at your local copies.

## Checks so far (2 × A100 80GB)

- With the guard and the default policy, predictions were identical to unpatched HERMES
  on all 18 devmini questions.
- A full run over a 225-question OVO-Bench set performed 801 guarded compressions with no
  violations.
- Default policy on the dev set: 64.8% accuracy (108 questions, 59 minutes).
