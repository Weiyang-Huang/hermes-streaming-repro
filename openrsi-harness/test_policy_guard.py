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

# 4. static check: bypasses found in review are rejected
bypasses = {
    "aliased from-import of a file reader": "from numpy import genfromtxt as g\ndef select_keep_indices(ctx): return []\n",
    "os via torch.sys.modules": "import torch\ndef select_keep_indices(ctx):\n    torch.sys.modules['os']\n",
    "numpy ctypeslib": "import numpy as np\ndef select_keep_indices(ctx):\n    np.ctypeslib\n",
    "submodule import": "import numpy.lib\ndef select_keep_indices(ctx): return []\n",
    "type() / class walk": "def select_keep_indices(ctx):\n    return type(ctx)\n",
}
for name, src in bypasses.items():
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
    expect(f"static: {name}", True, lambda p=f.name: G.load_policy(p))

# 5. the policy runs in a separate worker process (same results as running it in-process)
import importlib.util
DEFAULT = G.POLICY_PATH
def use_policy(path):
    if G._worker is not None:
        G._worker.close()
    G._worker = None
    G.POLICY_PATH = path

def policy_file(src):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(textwrap.dedent(src))
    return f.name

def toy_select_model(seq=40, q=5, nl=6, heads=4, vs=3, kv=20):
    torch.manual_seed(1)
    m = types.SimpleNamespace(num_layers=nl, visual_start_idx=vs, kv_size=kv, short_term_threshold=1,
                              long_term_threshold=4, device=torch.device("cpu"), _position_ids_cache=[None] * nl)
    m.kv_cache = [(torch.randn(1, 2, seq, 8).half(), torch.randn(1, 2, seq, 8).half()) for _ in range(nl)]
    attn = lambda: [torch.softmax(torch.randn(1, heads, q, seq + q), -1).half() for _ in range(nl)]
    return m, attn(), attn(), attn()

def in_process(path, m, a, b, c):
    spec = importlib.util.spec_from_file_location("p_inproc", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    L = [(k, v) for k, v in m.kv_cache]
    ctx = types.SimpleNamespace(attn_local=a, attn_global=b, attn_mixed=c, num_layers=m.num_layers,
        kv_size=m.kv_size, visual_start_idx=m.visual_start_idx, device=m.device,
        short_term_threshold=m.short_term_threshold, long_term_threshold=m.long_term_threshold,
        layer_lengths=[k.shape[2] for k, _ in L], total_budget=G.total_budget(m),
        keys=lambda l: L[l][0].clone(), values=lambda l: L[l][1].clone(),
        positions=lambda l: G._positions(m, l, L[l][0].shape[2], m.device))
    return [list(map(int, x)) for x in mod.select_keep_indices(ctx)]

def same_as_in_process(path):
    use_policy(path)
    m, a, b, c = toy_select_model()
    got = [t.tolist() for t in G.select(m, a, b, c)]
    want = in_process(path, m, a, b, c)
    if got != want:
        raise AssertionError("worker result differs from in-process result")

def raises_guard(fn):
    try:
        fn()
    except G.GuardViolation:
        raise
    except Exception as e:
        raise AssertionError(f"expected GuardViolation, got {type(e).__name__}: {e}")

expect("worker: default HERMES policy matches in-process", False, lambda: same_as_in_process(DEFAULT))
kv_policy = policy_file("""
    import torch
    def select_keep_indices(ctx):
        out = []
        for l in range(ctx.num_layers):
            k = ctx.keys(l).float(); p = ctx.positions(l); v = ctx.values(l)
            vs = ctx.visual_start_idx
            n = min(ctx.kv_size - (1 if l >= ctx.long_term_threshold else 0), k.shape[2] - vs)
            top = torch.topk(k[0, :, vs:].norm(dim=-1).mean(0) + 0 * p[0, vs:] + 0 * v[0, 0, vs:, 0], n)[1]
            out.append(list(range(vs)) + sorted((top + vs).tolist()))
        return out
""")
expect("worker: K/V/position requests match in-process", False, lambda: same_as_in_process(kv_policy))
state_policy = policy_file("""
    CALLS = {"n": 0}
    def select_keep_indices(ctx):
        CALLS["n"] += 1
        if CALLS["n"] == 2:
            raise ValueError("second call")
        vs = ctx.visual_start_idx
        return [list(range(vs)) + list(range(vs, vs + 5)) for _ in range(ctx.num_layers)]
""")
def two_calls():
    use_policy(state_policy)
    m, a, b, c = toy_select_model()
    G.select(m, a, b, c)
    G.select(m, a, b, c)
expect("worker: in-memory state persists across calls", True, lambda: raises_guard(two_calls))
lazy_policy = policy_file("""
    import torch
    def select_keep_indices(ctx):
        vs, n = ctx.visual_start_idx, len(ctx.attn_local)
        g = [a[0].float().mean(dim=(0, 1)) for a in ctx.attn_global]           # iterate
        tail = ctx.attn_mixed[-1][0].float().mean(dim=(0, 1))                  # negative index
        mid = [a[0].float().mean(dim=(0, 1)) for a in ctx.attn_local[1:3]]     # slice
        out = []
        for l in range(n):
            s = g[l] + tail + mid[l % 2]
            s = s[vs:ctx.layer_lengths[l]]
            k = min(ctx.kv_size - (1 if l >= ctx.long_term_threshold else 0), s.shape[0])
            out.append(list(range(vs)) + sorted((torch.topk(s, k)[1] + vs).tolist()))
        return out
""")
expect("worker: lazy attention (iterate / slice / negative index) matches in-process", False,
       lambda: same_as_in_process(lazy_policy))
def fetches_only_what_is_read():
    use_policy(policy_file("""
        def select_keep_indices(ctx):
            ctx.attn_local[2]; ctx.attn_local[2]; ctx.keys(1)
            vs = ctx.visual_start_idx
            return [list(range(vs + 5)) for _ in range(ctx.num_layers)]
    """))
    before = G._stats["fetches"]
    m, a, b, c = toy_select_model()
    G.select(m, a, b, c)
    if G._stats["fetches"] - before != 2:
        raise AssertionError(f"expected 2 layer fetches, got {G._stats['fetches'] - before}")
expect("worker: only layers the policy reads are sent, once each", False, fetches_only_what_is_read)
def shm_then_pipe():
    use_policy(DEFAULT)
    m, a, b, c = toy_select_model()
    p0 = G._stats["pipe_fetches"]
    first = [t.tolist() for t in G.select(m, a, b, c)]
    if G._stats["pipe_fetches"] != p0:
        raise AssertionError("tensors went through the pipe although shared memory was available")
    G._worker.shm.ok = False  # as if the shared-memory file could not grow
    second = [t.tolist() for t in G.select(m, a, b, c)]
    if G._stats["pipe_fetches"] == p0 or first != second:
        raise AssertionError("pipe fallback was not used or gave a different result")
expect("worker: shared memory is used, pipe fallback gives the same result", False, shm_then_pipe)
for name, src in {
    "policy exception": "def select_keep_indices(ctx):\n    raise RuntimeError('boom')\n",
    "float indices": "def select_keep_indices(ctx):\n    return [[0.5] for _ in range(ctx.num_layers)]\n",
    "wrong layer count": "def select_keep_indices(ctx):\n    return [[0, 1, 2]]\n",
    "invalid K request": "def select_keep_indices(ctx):\n    ctx.keys(10**6)\n",
}.items():
    path = policy_file(src)
    def run_bad(path=path):
        use_policy(path)
        m, a, b, c = toy_select_model()
        G.select(m, a, b, c)
    expect(f"worker: {name} is a candidate failure", True, lambda f=run_bad: raises_guard(f))
use_policy(DEFAULT)

# 6. isolation (only meaningful as root with HERMES_POLICY_USER set, as in the Judge)
if os.geteuid() == 0 and os.environ.get("HERMES_POLICY_USER"):
    secret = tempfile.NamedTemporaryFile("w", delete=False); secret.write("answer"); secret.close()
    os.chmod(secret.name, 0o600)
    outdir = tempfile.mkdtemp(); os.chmod(outdir, 0o755)
    use_policy(DEFAULT); m, a, b, c = toy_select_model(); G.select(m, a, b, c)  # creates the shm file
    r = G.probe_isolation([secret.name], [outdir, G._worker.shm.path])
    expect("isolation: worker runs as another user; cannot read answers or write results / shared memory", False,
           lambda: (_ for _ in ()).throw(AssertionError(str(r))) if (r["readable"] or r["writable"] or r["uid"] == 0) else None)
else:
    print("SKIP isolation test (needs root and HERMES_POLICY_USER)")
print(f"\n{ok} passed, {fail} failed"); sys.exit(1 if fail else 0)
