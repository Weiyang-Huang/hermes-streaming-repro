# HERMES streaming video QA: reproduction on OVO-Bench and StreamingBench subsets

An independent reproduction of [HERMES](https://github.com/haowei-freesky/HERMES)
(training-free streaming video understanding that manages the KV cache as hierarchical
memory) with **Qwen2.5-VL-7B-Instruct**, on fixed subsets of
[OVO-Bench](https://huggingface.co/datasets/JoeLeelyf/OVO-Bench) and
[StreamingBench](https://huggingface.co/datasets/mjuicem/StreamingBench).
It records accuracy, per-question cost, and two evaluation speedups that leave
HERMES's inputs unchanged.

Not affiliated with the HERMES authors. HERMES code is not redistributed here: the
scripts clone it at a pinned commit and apply small patches at setup time.

## Results

HERMES defaults: Qwen2.5-VL-7B-Instruct (fp16), 0.5 fps sampling, `kv_size` 6000,
HERMES commit `8d699b16a6bedb9086c1b39ec4253c6a1d1ce789`. Hardware: 2 × A100 80GB PCIe,
one HERMES process per GPU.

### OVO-Bench real-time + backward tracing: stratified subset, 225 questions

25 questions per task, drawn with `tools/make_subset.py --per-task 25 --seed 0` from
HERMES's `ovobench_realtime_backeward.json` (1468 questions).

| Task | Accuracy | Mean s / question | Max s |
|---|---|---|---|
| ACR action recognition | 72.0 | 36 | 159 |
| ATR attribute recognition | 60.0 | 49 | 172 |
| OJR object recognition | 76.0 | 55 | 187 |
| STU spatial understanding | 36.0 | 38 | 157 |
| OCR | 84.0 | 35 | 85 |
| FPD future prediction | 64.0 | 62 | 243 |
| EPM episodic memory | 44.0 | 103 | 282 |
| HLD hallucination detection | 28.0 | 141 | 495 |
| ASI action sequence inference | 60.0 | 17 | 78 |
| **Real-time perception (150)** | **65.3** | | |
| **Backward tracing (75)** | **44.0** | | |
| **Overall (225)** | **58.2** | **59** | |

Wall time: 2 h 07 min on 2 GPUs (223 GPU-minutes). Full report:
[`results/ovobench_rt-backward_subset225_seed0.txt`](results/ovobench_rt-backward_subset225_seed0.txt).

### StreamingBench real-time visual understanding: videos 1–100, 502 questions

| Task | n | Accuracy |
|---|---|---|
| Action recognition | 149 | 71.1 |
| Counting | 154 | 46.8 |
| Object recognition | 102 | 73.5 |
| Attribute recognition | 36 | 80.6 |
| Event understanding | 25 | 72.0 |
| Text-rich understanding | 20 | 90.0 |
| Other tasks (n ≤ 9 each) | 16 | — |
| **Overall** | **502** | **66.3** |

Wall time: 2 h 31 min on 2 GPUs (about 36 GPU-seconds per question). Full report:
[`results/streamingbench_realtime_videos1-100.txt`](results/streamingbench_realtime_videos1-100.txt).

### Reading these numbers

- These are **subsets**, so they are not directly comparable with full-benchmark
  numbers in the HERMES paper.
- Sampling noise is large: the standard error of overall accuracy is about ±3.3 points
  at 225 questions and about ±10 points for a 25-question task.
- Cost is dominated by HERMES itself, not by decoding (after the speedups below).
  Each 16-frame chunk triggers a predicted-question generation and an attention-based
  KV compression, so questions late in long videos (EPM, HLD) cost the most.
- HERMES splits questions across GPUs in file order, so one GPU can finish long after
  the other (99 vs 124 minutes here). Interleaving tasks in the annotation file
  balances the load.

## Evaluation speedups (inputs unchanged)

`tools/speed_patch.py` makes two changes to HERMES's video loading:

1. **Multi-threaded decoding.** `decord.VideoReader(num_threads=1)` becomes
   `num_threads=0` (automatic). The decoded frames are identical (same checksum); on one
   1440×1920 OVO-Bench video, decoding took 86 s with one thread and 36 s with
   automatic threading.
2. **Decode only what is used.** For regular video files whose questions all carry an
   `end_time`, HERMES decoded the whole video but only encodes the first
   `ceil(end_time × sample_fps)` sampled frames. The patch decodes from frame 0 to the
   last `end_time` plus two sampling steps, with the same sampling step, so the
   sampled frames are an exact prefix of the full-video frames and cover everything
   HERMES encodes.

Before the patch, a single GPU spent most of each question decoding full
high-resolution videos.

## Reproduce

Needs a Slurm cluster with GPUs (about 33 GB GPU memory per process for the 7B model)
and about 150 GB of disk.

```bash
git clone https://github.com/Weiyang-Huang/hermes-streaming-repro.git && cd hermes-streaming-repro
# edit --account / --partition in slurm/*.sbatch for your cluster
BASE=/path/with/150GB sbatch slurm/prepare.sbatch                 # CPU: env, model, data, patches
BASE=/path/with/150GB DATASETS="ovobench streamingbench" sbatch slurm/run_eval.sbatch
```

`prepare.sbatch` installs a Python 3.12 env with HERMES's `requirements_qwen.txt`,
downloads Qwen2.5-VL-7B-Instruct, the OVO-Bench source videos and StreamingBench
real-time videos 1–100, points the annotations at the local files
(`tools/fix_annotations.py`), applies `tools/speed_patch.py`, and writes the OVO-Bench
subset. Annotation entries whose video is not downloaded are dropped (StreamingBench:
100 videos, 502 questions kept).

Per-task timing from a run log:

```bash
python tools/timing_from_log.py hermes-eval-<jobid>.out \
  $BASE/HERMES/results/qwen2.5_vl_7b/ovobench/fps0.5-kv6000/results.csv 113 112
```

Environment used: Python 3.12.16, PyTorch 2.9.1 (CUDA 12.8), transformers 4.57.1,
decord 0.6.0. No flash-attention needed.

## Data and licenses

This repository contains only scripts and aggregate results. Videos and annotations
are downloaded from their sources: OVO-Bench is released under CC-BY-SA-4.0;
StreamingBench does not state a license on its Hugging Face page, so none of its data
is redistributed here. HERMES is MIT-licensed; the scripts here are MIT-licensed
(see `LICENSE`).

## Acknowledgements

HERMES and ReKV for the method and code, the OVO-Bench and StreamingBench authors for
the benchmarks, and the Qwen team for Qwen2.5-VL.
