"""FROZEN: runs the editable token-selection policy and enforces "select only, never synthesize".

Isolation: memory_policy.py never runs inside the HERMES process. It runs in a separate worker
process (policy_worker.py) that receives cache metadata and, layer by layer as the policy reads
them, copies of the pseudo-question attention maps and of K / V / position ids, and returns only a
JSON list of kept indices per layer. Tensor bytes travel through a shared-memory file that only
this process can write (HERMES_POLICY_SHM_DIR, default /dev/shm when it has room, else a private
temporary directory); if it cannot be grown they go through the pipe instead. Set
HERMES_POLICY_USER to run the worker as that unprivileged Unix user (this needs root), so it cannot
read annotations or answers, write results or code, or touch the HERMES process. Set
HERMES_POLICY_REQUIRE_ISOLATION=1 (as the Judge does) to refuse to run without that user.

Checks; any violation raises GuardViolation and stops the run.
  1. static check of memory_policy.py (allowlisted imports, banned names and attributes, no attribute
     writes, no training). This is defence in depth; the process boundary is the real barrier.
  2. index check (integer, strictly increasing, in range, text prefix kept, total budget)
  3. cache check after every compression: each kept V row (and K row when its position is
     unchanged) must be bit-identical to the chosen original row; the only extra row allowed is
     HERMES's mean-summary slot on long-term layers, which must equal the mean of evicted rows.
A worker crash, a policy exception or a malformed reply also raises GuardViolation.
"""
import ast
import atexit
import json
import mmap
import os
import pwd
import shutil
import subprocess
import sys
import tempfile
import time
import types

import torch

from inference import policy_worker as W

POLICY_PATH = os.environ.get(
    "HERMES_POLICY_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory_policy.py"))
WORKER_PATH = os.path.abspath(W.__file__)

# import allowlist: `import X [as Y]` for these modules only ...
ALLOWED_IMPORTS = {"torch", "torch.nn.functional", "math", "numpy"}
# ... and `from M import a, b` only for these modules (each imported name is checked too)
ALLOWED_FROM = {"torch": None, "torch.nn": {"functional"}, "torch.nn.functional": None, "math": None, "numpy": None}
BANNED_NAMES = {
    "setattr", "getattr", "delattr", "globals", "locals", "vars", "exec", "eval", "compile",
    "__import__", "open", "input", "breakpoint", "memoryview", "type", "object", "super",
}
BANNED_ATTRS = {
    # training / learned parameters
    "Parameter", "optim", "backward", "grad", "autograd", "requires_grad", "requires_grad_",
    "enable_grad", "set_grad_enabled", "nn",
    # file / code loading
    "load", "save", "loadtxt", "savetxt", "genfromtxt", "fromfile", "tofile", "memmap", "fromregex",
    "DataSource", "from_file", "hub", "utils", "ops", "classes", "jit", "library", "compile",
    # reaching the interpreter, the OS or native code through module attributes
    "sys", "os", "modules", "builtins", "importlib", "subprocess", "ctypes", "ctypeslib", "lib",
    "f2py", "distutils", "testing", "io", "pickle", "marshal", "mmap", "socket", "signal",
    "multiprocessing", "serialization", "package", "cuda_path", "system", "popen", "spawn",
    "load_library", "frame", "f_globals", "f_locals", "gi_frame", "cr_frame", "tb_frame",
}


class GuardViolation(RuntimeError):
    pass


def static_check(path=POLICY_PATH):
    """Return a list of problems found in the policy source (empty list = OK)."""
    src = open(path).read()
    tree = ast.parse(src, filename=path)
    problems = []

    def bad(node, msg):
        problems.append(f"line {getattr(node, 'lineno', '?')}: {msg}")

    def attr_targets(t):
        if isinstance(t, ast.Attribute):
            yield t
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                yield from attr_targets(e)
        elif isinstance(t, ast.Starred):
            yield from attr_targets(t.value)

    def bad_name(name):
        return name.startswith("_") or name in BANNED_NAMES or name in BANNED_ATTRS

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in ALLOWED_IMPORTS:
                    bad(node, f"import of '{a.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level or mod not in ALLOWED_FROM:
                bad(node, f"import from '{mod}' is not allowed")
            else:
                only = ALLOWED_FROM[mod]
                for a in node.names:
                    if a.name == "*":
                        bad(node, "star imports are not allowed")
                    elif only is not None and a.name not in only:
                        bad(node, f"'from {mod} import {a.name}' is not allowed")
                    elif only is None and bad_name(a.name):
                        bad(node, f"importing '{a.name}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            bad(node, f"use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                bad(node, f"private attribute '.{node.attr}' is not allowed")
            elif node.attr in BANNED_ATTRS:
                bad(node, f"attribute '.{node.attr}' is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bad(node, "global/nonlocal is not allowed")
        if isinstance(node, ast.alias) and node.asname and node.asname.startswith("_"):
            bad(node, f"private alias '{node.asname}' is not allowed")
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for t in targets:
                for at in attr_targets(t):
                    bad(node, f"assigning to attribute '.{at.attr}' is not allowed")
    return problems


def load_policy(path=POLICY_PATH):
    """Static check only. The policy itself is executed solely inside the worker process."""
    problems = static_check(path)
    if problems:
        raise GuardViolation("memory_policy.py failed the static check:\n  " + "\n  ".join(problems))
    return path


class SharedBuffer:
    """Shared-memory file for tensor payloads: written here, mapped read-only by the worker."""
    ALIGN = 64

    def __init__(self, directory):
        fd, self.path = tempfile.mkstemp(prefix="hermes_policy_shm_", dir=directory)
        os.fchmod(fd, 0o644)  # the policy user may read it; only this process can write it
        self.fd, self.size, self.mm, self.ok = fd, 0, None, True

    @staticmethod
    def pick_dir(fallback):
        d = os.environ.get("HERMES_POLICY_SHM_DIR")
        if d:
            return d
        try:
            st = os.statvfs("/dev/shm")
            if st.f_bavail * st.f_frsize >= (4 << 30):
                return "/dev/shm"
        except OSError:
            pass
        return fallback

    def _ensure(self, need):
        if need <= self.size:
            return True
        new = max(need, self.size * 3 // 2, 64 << 20)
        try:
            os.posix_fallocate(self.fd, 0, new)  # ENOSPC here instead of SIGBUS on a full tmpfs
        except OSError:
            self.ok = False
            return False
        if self.mm is not None:
            self.mm.close()
        self.mm, self.size = mmap.mmap(self.fd, new), new
        return True

    def put(self, tensors, metas):
        if not self.ok:
            return False
        tensors = [(name, t.detach().contiguous()) for name, t in tensors]
        offsets, end = [], 0
        for _, t in tensors:
            offsets.append(end)
            end += -(-t.numel() * t.element_size() // self.ALIGN) * self.ALIGN
        if not self._ensure(end):
            return False
        for (name, t), off in zip(tensors, offsets):
            n = t.numel() * t.element_size()
            if n:
                dst = torch.frombuffer(self.mm, dtype=torch.uint8, count=n, offset=off)
                dst.copy_(t.reshape(-1).view(torch.uint8))
                del dst
            metas.append(dict(W._meta(name, t), offset=off))
        return True

    def close(self):
        try:
            if self.mm is not None:
                self.mm.close()
            os.close(self.fd)
        except (OSError, BufferError):
            pass
        try:
            os.unlink(self.path)
        except OSError:
            pass


class _Worker:
    """One long-lived policy worker per HERMES process (keeps the policy's in-memory state)."""

    def __init__(self, policy_path):
        user = os.environ.get("HERMES_POLICY_USER") or None
        if os.environ.get("HERMES_POLICY_REQUIRE_ISOLATION") == "1" and (user is None or os.geteuid() != 0):
            raise RuntimeError("isolation required: run as root with HERMES_POLICY_USER set "
                               "(infrastructure error, not a candidate failure)")
        self.tmp = tempfile.mkdtemp(prefix="hermes_policy_")
        os.chmod(self.tmp, 0o755)
        policy_copy = os.path.join(self.tmp, "memory_policy.py")
        shutil.copyfile(policy_path, policy_copy)
        os.chmod(policy_copy, 0o444)
        home = os.path.join(self.tmp, "home")
        os.mkdir(home, 0o700)
        kw = {}
        if user is not None:
            pw = pwd.getpwnam(user)
            os.chown(home, pw.pw_uid, pw.pw_gid)
            kw = dict(user=pw.pw_uid, group=pw.pw_gid, extra_groups=[])
        self.shm = SharedBuffer(SharedBuffer.pick_dir(self.tmp))
        to_w_r, to_w_w = os.pipe()
        from_w_r, from_w_w = os.pipe()
        env = {"PATH": "/usr/bin:/bin", "HOME": home, "TMPDIR": home,
               "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
        if os.environ.get("LD_LIBRARY_PATH"):
            env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]
        if not env["CUDA_VISIBLE_DEVICES"]:
            env.pop("CUDA_VISIBLE_DEVICES")
        self.proc = subprocess.Popen(
            [sys.executable, "-I", WORKER_PATH, str(to_w_r), str(from_w_w), policy_copy, self.shm.path],
            pass_fds=(to_w_r, from_w_w), stdin=subprocess.DEVNULL, stdout=sys.stderr.fileno(),
            env=env, cwd=home, umask=0o077, **kw)
        os.close(to_w_r)
        os.close(from_w_w)
        self.to_w = os.fdopen(to_w_w, "wb")
        self.from_w = os.fdopen(from_w_r, "rb", buffering=0)
        atexit.register(self.close)

    def call(self, header, layers):
        try:
            W.send(self.to_w, header)
            while True:
                reply, _ = W.recv(self.from_w, allow_tensors=False)
                op = reply.get("op")
                if op == "get":
                    what, l = reply.get("what"), reply.get("layer")
                    if what not in LAYER_FIELDS or isinstance(l, bool) or not isinstance(l, int) \
                            or not 0 <= l < len(layers):
                        raise GuardViolation(f"policy worker made an invalid request: {reply!r:.200}")
                    metas = W.send(self.to_w, {"op": "data"}, [("t", layers[l][what]())], shm=self.shm)
                    _stats["fetches"] += 1
                    _stats["fetch_mb"] += sum(m["nbytes"] for m in metas) / 2**20
                    _stats["pipe_fetches"] += sum("offset" not in m for m in metas)
                elif op == "result":
                    return reply.get("keep")
                elif op == "error":
                    raise GuardViolation(f"policy raised an exception: {str(reply.get('msg'))[:2000]}")
                else:
                    raise GuardViolation(f"policy worker sent an unknown message: {reply!r:.200}")
        except GuardViolation:
            raise
        except (EOFError, BrokenPipeError, ValueError, KeyError, TypeError) as e:
            code = self.proc.poll()
            raise GuardViolation(f"policy worker failed ({type(e).__name__}: {e}; exit code {code})")

    def close(self):
        try:
            self.to_w.close()
        except Exception:
            pass
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.shm.close()
        shutil.rmtree(self.tmp, ignore_errors=True)


LAYER_FIELDS = ("local", "global", "mixed", "keys", "values", "positions")
_worker = None
_stats = {"shrinks": 0, "compactions": 0, "calls": 0, "worker_s": 0.0, "fetches": 0, "fetch_mb": 0.0,
          "pipe_fetches": 0}


def _layers(model):
    return [(kv[0], kv[1]) for kv in model.kv_cache]


def _positions(model, layer_idx, length, device):
    pos = model._position_ids_cache[layer_idx]
    if pos is None or pos.shape[1] != length:  # same default the frozen shrink uses
        pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(0).expand(3, -1)
    return pos.clone()


def total_budget(model):
    return model.num_layers * (model.visual_start_idx + model.kv_size)


def select(model, attn_local, attn_global, attn_mixed):
    """Called by the frozen pseudo_forward instead of HERMES's built-in scorer."""
    global _worker
    if _worker is None:
        load_policy(POLICY_PATH)  # static check first
        _worker = _Worker(POLICY_PATH)
    layers = _layers(model)
    lengths = [k.shape[2] for k, _ in layers]
    header = {
        "op": "select", "device": str(model.device), "num_layers": model.num_layers,
        "kv_size": model.kv_size, "visual_start_idx": model.visual_start_idx,
        "short_term_threshold": model.short_term_threshold, "long_term_threshold": model.long_term_threshold,
        "layer_lengths": lengths, "total_budget": total_budget(model),
    }
    # each entry is produced only if the policy asks for it (the worker caches it for the call)
    per_layer = [{"local": (lambda l=l: attn_local[l]), "global": (lambda l=l: attn_global[l]),
                  "mixed": (lambda l=l: attn_mixed[l]), "keys": (lambda k=k: k), "values": (lambda v=v: v),
                  "positions": (lambda l=l, k=k: _positions(model, l, k.shape[2], k.device))}
                 for l, (k, v) in enumerate(layers)]
    t0 = time.perf_counter()
    keep = _worker.call(header, per_layer)
    _stats["calls"] += 1
    _stats["worker_s"] += time.perf_counter() - t0
    return _check_indices(model, keep, lengths)


def probe_isolation(read_paths, write_dirs):
    """Run the worker's self-test as the configured policy user; returns what it could read / write."""
    user = os.environ.get("HERMES_POLICY_USER") or None
    kw = {}
    if user is not None:
        pw = pwd.getpwnam(user)
        kw = dict(user=pw.pw_uid, group=pw.pw_gid, extra_groups=[])
    out = subprocess.run([sys.executable, "-I", WORKER_PATH, "--probe", *read_paths, "--write", *write_dirs],
                         capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"}, cwd="/", check=True, **kw)
    return json.loads(out.stdout.strip().splitlines()[-1])


def _check_indices(model, keep, lengths):
    if not isinstance(keep, (list, tuple)) or len(keep) != model.num_layers:
        raise GuardViolation(f"policy must return one index list per layer ({model.num_layers})")
    vs, out = model.visual_start_idx, []
    for l, idx in enumerate(keep):
        t = torch.as_tensor(idx, device=model.device)
        if t.dim() != 1 or t.dtype not in (torch.int64, torch.int32, torch.int16, torch.uint8):
            raise GuardViolation(f"layer {l}: indices must be a 1-D integer sequence")
        t = t.long()
        if t.numel() <= vs or not torch.equal(t[:vs], torch.arange(vs, device=t.device)):
            raise GuardViolation(f"layer {l}: the first {vs} text-prefix entries must be kept")
        if t.numel() > 1 and not bool((t[1:] > t[:-1]).all()):
            raise GuardViolation(f"layer {l}: indices must be strictly increasing (no duplicates)")
        if int(t[-1]) >= lengths[l]:
            raise GuardViolation(f"layer {l}: index {int(t[-1])} out of range (cache length {lengths[l]})")
        out.append(t)
    return out


def verified_shrink(model, keep):
    """Frozen replacement for the direct call to _shrink_positions_and_rerotate_keys."""
    layers = _layers(model)
    lengths = [k.shape[2] for k, _ in layers]
    keep = _check_indices(model, keep, lengths)
    lt = model.long_term_threshold
    planned = sum(len(t) + (1 if (l >= lt and len(t) < lengths[l]) else 0) for l, t in enumerate(keep))
    if planned > total_budget(model):
        raise GuardViolation(f"cache would hold {planned} entries, budget is {total_budget(model)}")

    old = [(k.clone(), v.clone(), _positions(model, l, k.shape[2], k.device)) for l, (k, v) in enumerate(layers)]
    model._shrink_positions_and_rerotate_keys(keep)

    new_layers = _layers(model)
    if sum(k.shape[2] for k, _ in new_layers) > total_budget(model):
        raise GuardViolation("cache exceeds the budget after compression")
    for l, ((k_old, v_old, pos_old), (k_new, v_new), idx) in enumerate(zip(old, new_layers, keep)):
        n, evicted = len(idx), len(idx) < lengths[l]
        extra = 1 if (l >= lt and evicted) else 0
        if k_new.shape[2] != n + extra or v_new.shape[2] != n + extra:
            raise GuardViolation(f"layer {l}: expected {n + extra} entries after compression, got {v_new.shape[2]}")
        idx = idx.to(v_old.device)
        if not torch.equal(v_new[:, :, :n], v_old.index_select(2, idx)):
            raise GuardViolation(f"layer {l}: kept V rows are not the original rows")
        pos_new = model._position_ids_cache[l]
        if torch.equal(pos_new[:, :n].to(pos_old.device), pos_old[:, idx.to(pos_old.device)]):
            if not torch.equal(k_new[:, :, :n], k_old.index_select(2, idx)):
                raise GuardViolation(f"layer {l}: kept K rows are not the original rows")
        else:
            _stats["compactions"] += 1  # positions re-indexed by the frozen code; K is re-rotated
        if extra:
            mask = torch.ones(lengths[l], dtype=torch.bool, device=v_old.device)
            mask[idx] = False
            pruned = torch.nonzero(mask).squeeze(1)
            if not torch.equal(v_new[:, :, n:], v_old.index_select(2, pruned).mean(dim=2, keepdim=True)):
                raise GuardViolation(f"layer {l}: summary slot is not the mean of evicted V rows")
    _stats["shrinks"] += 1
    if _stats["shrinks"] % 50 == 1:
        print(f"[policy_guard] ok: {_stats['shrinks']} compressions verified, "
              f"{_stats['compactions']} position compactions, {_stats['calls']} policy calls "
              f"({_stats['worker_s']:.1f} s in worker; {_stats['fetches']} layer fetches, "
              f"{_stats['fetch_mb']:.0f} MiB, {_stats['pipe_fetches']} via pipe), total entries "
              f"{sum(k.shape[2] for k, _ in new_layers)}/{total_budget(model)}", flush=True)
