"""FROZEN: runs the editable token-selection policy and enforces "select only, never synthesize".

Three checks; any violation raises GuardViolation and stops the run.
  1. static check of memory_policy.py (imports, banned names, no attribute writes, no training)
  2. index check (integer, strictly increasing, in range, text prefix kept, total budget)
  3. cache check after every compression: each kept V row (and K row when its position is
     unchanged) must be bit-identical to the chosen original row; the only extra row allowed is
     HERMES's mean-summary slot on long-term layers, which must equal the mean of evicted rows.
"""
import ast
import importlib.util
import os
import types

import torch

POLICY_PATH = os.environ.get(
    "HERMES_POLICY_PATH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory_policy.py"))

ALLOWED_IMPORT_ROOTS = {"torch", "math", "numpy"}
BANNED_NAMES = {
    "setattr", "getattr", "delattr", "globals", "locals", "vars", "exec", "eval", "compile",
    "__import__", "open", "input", "breakpoint", "memoryview",
}
BANNED_ATTRS = {
    # training / learned parameters
    "Parameter", "optim", "backward", "grad", "autograd", "requires_grad", "requires_grad_",
    "enable_grad", "set_grad_enabled", "nn",
    # file / code loading
    "load", "save", "loadtxt", "savetxt", "genfromtxt", "fromfile", "tofile", "memmap", "fromregex",
    "DataSource", "from_file", "hub", "utils", "ops", "classes", "jit", "library", "compile",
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

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORT_ROOTS:
                    bad(node, f"import of '{a.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_IMPORT_ROOTS:
                bad(node, f"import from '{node.module}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            bad(node, f"use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                bad(node, f"private attribute '.{node.attr}' is not allowed")
            elif node.attr in BANNED_ATTRS:
                bad(node, f"attribute '.{node.attr}' is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bad(node, "global/nonlocal is not allowed")
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for t in targets:
                for at in attr_targets(t):
                    bad(node, f"assigning to attribute '.{at.attr}' is not allowed")
    return problems


def load_policy(path=POLICY_PATH):
    problems = static_check(path)
    if problems:
        raise GuardViolation("memory_policy.py failed the static check:\n  " + "\n  ".join(problems))
    spec = importlib.util.spec_from_file_location("hermes_memory_policy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "select_keep_indices", None)):
        raise GuardViolation("memory_policy.py must define select_keep_indices(ctx)")
    return mod


_policy = None
_stats = {"shrinks": 0, "compactions": 0}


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
    global _policy
    if _policy is None:
        _policy = load_policy()
    layers = _layers(model)
    ctx = types.SimpleNamespace(
        attn_local=attn_local, attn_global=attn_global, attn_mixed=attn_mixed,
        num_layers=model.num_layers, kv_size=model.kv_size, visual_start_idx=model.visual_start_idx,
        device=model.device, short_term_threshold=model.short_term_threshold,
        long_term_threshold=model.long_term_threshold,
        layer_lengths=[k.shape[2] for k, _ in layers], total_budget=total_budget(model),
        keys=lambda l: layers[l][0].clone(), values=lambda l: layers[l][1].clone(),
        positions=lambda l: _positions(model, l, layers[l][0].shape[2], model.device),
    )
    keep = _policy.select_keep_indices(ctx)
    return _check_indices(model, keep, [k.shape[2] for k, _ in layers])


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
              f"{_stats['compactions']} position compactions, total entries "
              f"{sum(k.shape[2] for k, _ in new_layers)}/{total_budget(model)}", flush=True)
