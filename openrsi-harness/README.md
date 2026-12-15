# Selection-only policy harness for HERMES

A guarded interface for studying KV-cache **token selection** in
[HERMES](https://github.com/haowei-freesky/HERMES) at commit
`8d699b16a6bedb9086c1b39ec4253c6a1d1ce789` (Qwen2.5-VL-7B-Instruct, fp16, 0.5 fps,
`kv_size` 6000). It is the starting point of an OpenRSI-Index task proposal.

HERMES's own token scoring is moved, unchanged, into one editable file. That file runs in
a separate worker process, never inside HERMES. A frozen guard checks every compression and
aborts the run if the cache holds anything other than original KV entries plus HERMES's
unchanged mean-summary slot.

## Files

| Path | Role |
|---|---|
| `inference/memory_policy.py` | **Editable.** `select_keep_indices(ctx)` returns, for each layer, the indices of the original KV entries to keep. The default is HERMES's scoring (pseudo-question attention, recency weighting, cross-layer smoothing, uniform per-layer budget), moved here verbatim. |
| `inference/policy_guard.py` | **Frozen.** Starts the policy worker and enforces the checks below. |
| `inference/policy_worker.py` | **Frozen.** The worker process that runs `memory_policy.py` and returns only index lists. |
| `apply_policy_guard.py` | Wires the guard into `inference/qwenvl_hermes.py` (5 changed lines; keeps a `.prepatch` backup). |
| `add_dev_configs.py` | Adds the `ovobench_dev` and `ovobench_devmini` datasets to `video_qa/run_infer.py`. |
| `data/ovobench/ovobench_dev108.json` | OVO-Bench real-time + backward-tracing dev set: 12 questions per task, 9 tasks, 108 questions. Entries are copied verbatim from HERMES's `data/ovobench/ovobench_realtime_backeward.json`. |
| `data/ovobench/ovobench_devmini18.json` | 2 questions per task (18 questions), for quick smoke tests. |
| `data/ovobench/ovobench_judge225.json` | Judge (scoring) set: 25 questions per task, 9 tasks, 225 questions, 173 videos, drawn from the same HERMES file. It shares no video with the dev set and no question with the public seed-0 subset. In the task it is given to the Judge only and is never placed in the agent's workspace. |
| `check_judge_set.py` | Recomputes the exclusions from public files and checks the Judge set (verbatim entries, 25 distinct per task, no dev video, no seed-0 question). |
| `test_policy_guard.py` | CPU tests: the default policy passes; cheating policies, static-check bypasses and synthesized caches are rejected; the worker gives the same result as running the policy in-process; worker failures are caught. As root with `HERMES_POLICY_USER` set, it also checks that the worker cannot read a private file or write results or the shared-memory file. |

## The guard

0. **Process isolation.** `memory_policy.py` runs in a long-lived worker process
   (`policy_worker.py`, started with `python -I`, a minimal environment and its own empty
   home directory). The worker receives cache metadata and, only for the layers the policy
   reads, copies of attention maps and K / V / position ids; it never receives question
   text, answers, file paths or model weights. It returns plain JSON index lists, and the
   HERMES process never unpickles anything it sends. Tensor bytes go through a
   shared-memory file that only the HERMES process can write (pipe fallback if it cannot be
   grown). Module-level state in the policy persists across calls within one run.
   - `HERMES_POLICY_USER=<user>` (needs root) runs the worker as that unprivileged user,
     so it cannot read annotations or answers, write results or code, or signal HERMES.
   - `HERMES_POLICY_REQUIRE_ISOLATION=1` refuses to run without that user (an
     infrastructure error, not a candidate failure).
   - `HERMES_POLICY_SHM_DIR` overrides the shared-memory directory (default `/dev/shm`
     when it has at least 4 GiB free, else a private temporary directory).

   A worker crash, a policy exception or a malformed reply stops the run like any other
   violation.
1. **Static check** of `memory_policy.py`, as defence in depth: imports only `torch`,
   `torch.nn.functional`, `math` and `numpy`, with every `from ... import` name checked;
   no `exec`, `eval`, `open`, `type`, `getattr`/`setattr`, `global`/`nonlocal`, private
   attributes or attribute assignment; no `Parameter`, `optim`, `backward` or other
   training or file-loading APIs; no module attributes that reach the interpreter, the OS
   or native code (`sys`, `os`, `modules`, `ctypeslib`, `lib`, ...).
2. **Index check**: one 1-D integer index list per layer, strictly increasing, in range,
   text prefix kept, and the total number of cache entries over all layers within
   `num_layers × (text prefix + kv_size)`. The budget can be split unevenly across layers.
3. **Cache check** after every compression: kept V rows are bit-identical to the chosen
   original rows. K rows are bit-identical wherever the position is unchanged (HERMES
   re-rotates K when it compacts positions). The only extra row allowed is the
   mean-summary slot on long-term layers, which must equal the mean of the evicted rows.

`ctx` exposes the three pseudo-question attention maps (`ctx.attn_local[l]` etc.,
read-only per-layer sequences fetched on first access), copies of each layer's K, V and
position ids (`ctx.keys(l)`, `ctx.values(l)`, `ctx.positions(l)`), the layer groups, the
current layer lengths and the total budget. Pseudo-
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

## Judge set eligibility

After excluding every video used by the dev set and every question in the seed-0 subset, the
questions left per task are: ACR 49, ATR 66, OJR 107, STU 115, OCR 87, FPD 47, EPM 201, HLD 122,
ASI 111. Every task has at least 25. `python check_judge_set.py` reproduces these numbers.

## Checks so far (A100 80GB)

- With the in-process guard and the default policy, predictions were identical to
  unpatched HERMES on all 18 devmini questions.
- A full in-process guarded run over the Judge set performed 801 compressions with no
  violations.
- Default policy: 64.8% on the dev set (108 questions, 59 minutes, 2 GPUs) and 57.8% on the
  Judge set (225 questions, 2 h 35 min, 2 GPUs).
- With the policy in the worker process: all 30 CPU tests pass (the isolation-user test is
  skipped without root), and predictions were identical to the in-process runs on all 18
  devmini and all 108 dev questions (dev 64.8%, 851+ verified compressions, no
  violations). Worker time averaged about 0.6 s per policy call, including the policy's
  own computation (1 GPU).
