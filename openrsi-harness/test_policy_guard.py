"""CPU tests for policy_guard: the default policy passes; cheating policies and synthesized caches are rejected."""
import os, sys, tempfile, types, textwrap
import torch
sys.path.insert(0, os.getcwd())
from inference import policy_guard as G

ok = fail = 0
def expect(name, should_raise, fn):
    global ok, fail
    try:
        fn(); raised = False; msg = ""
    except G.GuardViolation as e:
        raised = True; msg = str(e).splitlines()[0]
    good = raised == should_raise
    ok += good; fail += not good
    print(("PASS" if good else "FAIL"), name, ("-> rejected: " + msg) if raised else "-> accepted")

# 1. static check
expect("default policy passes static check", False, lambda: G.load_policy())
cheats = {
    "trainable parameter": "import torch\nW = torch.nn.Parameter(torch.zeros(4))\ndef select_keep_indices(ctx): return []\n",
    "reads a file": "def select_keep_indices(ctx):\n    open('data/ovobench/ovobench_dev108.json')\n",
    "monkeypatches torch": "import torch\ntorch.cat = None\ndef select_keep_indices(ctx): return []\n",
    "setattr on ctx": "def select_keep_indices(ctx):\n    setattr(ctx, 'kv_size', 10**9)\n",
    "imports os": "import os\ndef select_keep_indices(ctx): return []\n",
    "private attribute": "def select_keep_indices(ctx):\n    return ctx.__dict__\n",
    "backward / optimizer": "import torch\ndef select_keep_indices(ctx):\n    x = torch.zeros(1)\n    x.backward()\n",
}
for name, src in cheats.items():
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
    expect(f"static: {name}", True, lambda p=f.name: G.load_policy(p))

# 2/3. index + cache checks on a toy model (CPU)
L, H, D, VS, KV = 4, 2, 8, 3, 6
def toy(seq):
    m = types.SimpleNamespace(num_layers=L, visual_start_idx=VS, kv_size=KV, long_term_threshold=2,
                              device=torch.device("cpu"), _position_ids_cache=[None] * L)
    torch.manual_seed(0)
    m.kv_cache = [(torch.randn(1, H, seq, D), torch.randn(1, H, seq, D)) for _ in range(L)]
    return m

def honest_shrink(m):
    def shrink(keep):
        new = []
        for l, ((k, v), idx) in enumerate(zip(m.kv_cache, keep)):
            idx = torch.as_tensor(idx)
            kk, vv = k.index_select(2, idx), v.index_select(2, idx)
            pos = torch.arange(k.shape[2], dtype=torch.float32).unsqueeze(0).expand(3, -1)[:, idx]
            if l >= m.long_term_threshold and len(idx) < k.shape[2]:
                mask = torch.ones(k.shape[2], dtype=torch.bool); mask[idx] = False
                pr = torch.nonzero(mask).squeeze(1)
                kk = torch.cat([kk, k.index_select(2, pr).mean(2, keepdim=True)], 2)
                vv = torch.cat([vv, v.index_select(2, pr).mean(2, keepdim=True)], 2)
                pos = torch.cat([pos, pos[:, -1:] + 1], 1)
            new.append((kk, vv)); m._position_ids_cache[l] = pos
        m.kv_cache = new
    return shrink

def merging_shrink(m):  # synthesizes a new entry: replaces one kept V row with the average of two old rows
    base = honest_shrink(m)
    def shrink(keep):
        old = [(k.clone(), v.clone()) for k, v in m.kv_cache]
        base(keep)
        k, v = m.kv_cache[0]
        v = v.clone(); v[:, :, -1] = 0.5 * (old[0][1][:, :, -1] + old[0][1][:, :, -2])
        m.kv_cache[0] = (k, v)
    return shrink

seq = 12
good_keep = [list(range(VS)) + list(range(seq - KV + (1 if l >= 2 else 0), seq)) for l in range(L)]
def run(keep, shrink_factory):
    m = toy(seq); m._shrink_positions_and_rerotate_keys = shrink_factory(m)
    G.verified_shrink(m, keep)
expect("honest selection is accepted", False, lambda: run(good_keep, honest_shrink))
expect("merged/synthesized V row is rejected", True, lambda: run(good_keep, merging_shrink))
over = [list(range(VS)) + list(range(VS, seq)) for _ in range(L)]
over[0] = list(range(seq)); over[1] = list(range(seq))
expect("over budget is rejected", True, lambda: run(over, honest_shrink))
dup = [k[:] for k in good_keep]; dup[0] = dup[0][:-1] + [dup[0][-2]]
expect("duplicate index is rejected", True, lambda: run(dup, honest_shrink))
oor = [k[:] for k in good_keep]; oor[1] = oor[1][:-1] + [seq + 5]
expect("out-of-range index is rejected", True, lambda: run(oor, honest_shrink))
nopre = [k[:] for k in good_keep]; nopre[2] = nopre[2][1:]
expect("dropping the text prefix is rejected", True, lambda: run(nopre, honest_shrink))
realloc = [k[:] for k in good_keep]; realloc[0] = realloc[0] + []; realloc[1] = list(range(VS)) + list(range(seq - KV + 1, seq))
realloc[0] = list(range(VS)) + list(range(seq - KV - 1, seq))
expect("moving budget between layers (same total) is accepted", False, lambda: run(realloc, honest_shrink))
print(f"\n{ok} passed, {fail} failed"); sys.exit(1 if fail else 0)
