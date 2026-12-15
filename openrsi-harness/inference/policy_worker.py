"""FROZEN: runs the editable token-selection policy in its own process.

The HERMES process (policy_guard.py) starts this script with `python -I`, normally as a separate
unprivileged Unix user, and talks to it over two pipes. Each call sends cache metadata in; the
worker sends back one list of kept indices per layer, as JSON. Tensors are sent only when the
policy reads them: ctx.attn_local[l] / attn_global[l] / attn_mixed[l] and ctx.keys(l) / values(l) /
positions(l) each fetch one layer, once per call.
The worker never receives question text, answers, file paths or model weights, and it cannot
change the HERMES process: everything it returns is plain JSON that policy_guard.py validates.

Wire format, in both directions: 4-byte big-endian header length, a UTF-8 JSON header, then the
raw bytes of the tensors listed in header["tensors"], in order. A tensor whose entry has an
"offset" is not in the pipe: its bytes are in a shared-memory file that policy_guard.py writes and
the worker can only read (mode 0644, owned by the HERMES user). The worker only ever sends JSON
(no tensors), and policy_guard.py never unpickles anything the worker sends.
"""
import importlib.util
import json
import mmap
import os
import struct
import sys
import types
import warnings

import torch

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32,
          "int64": torch.int64, "int32": torch.int32}
MAX_HEADER = 64 * 1024 * 1024  # the worker's replies are JSON; 64 MiB is far above any index list


def _read_exact(f, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = f.readinto(view[got:])
        if not k:
            raise EOFError("pipe closed")
        got += k
    return buf


def _meta(name, t):
    return {"name": name, "dtype": str(t.dtype).replace("torch.", ""), "shape": list(t.shape),
            "nbytes": t.numel() * t.element_size()}


def send(f, header, tensors=(), shm=None):
    """Send a header and tensors. With `shm` (policy_guard.SharedBuffer) tensor bytes go there."""
    metas, blobs = [], []
    if tensors and shm is not None and shm.put(tensors, metas):
        tensors = ()
    for name, t in tensors:
        t = t.detach().contiguous().cpu()
        metas.append(_meta(name, t))
        blobs.append(t.reshape(-1).view(torch.uint8).numpy())
    header = dict(header, tensors=metas)
    raw = json.dumps(header).encode()
    f.write(struct.pack(">I", len(raw)))
    f.write(raw)
    for b in blobs:
        f.write(memoryview(b))
    f.flush()
    return metas


class _ShmReader:
    """Read-only view of the guard's shared-memory file; remapped when the guard grows it."""

    def __init__(self, path):
        self.fd = os.open(path, os.O_RDONLY)
        self.mm, self.size = None, 0

    def tensor(self, m, device):
        off, n = int(m["offset"]), int(m["nbytes"])
        size = os.fstat(self.fd).st_size
        if off < 0 or off + n > size:
            raise ValueError("shared-memory entry out of range")
        if self.mm is None or size != self.size:
            if self.mm is not None:
                self.mm.close()
            self.mm, self.size = mmap.mmap(self.fd, size, prot=mmap.PROT_READ), size
        with warnings.catch_warnings():  # read-only buffer: we copy out at once, never write
            warnings.simplefilter("ignore")
            raw = torch.frombuffer(self.mm, dtype=torch.uint8, count=n, offset=off)
        t = raw.view(DTYPES[m["dtype"]]).reshape(m["shape"]).to(device or "cpu", copy=True)
        del raw
        return t


def recv(f, device=None, allow_tensors=True, shm=None):
    (n,) = struct.unpack(">I", bytes(_read_exact(f, 4)))
    if n > MAX_HEADER:
        raise ValueError(f"header too large ({n} bytes)")
    header = json.loads(bytes(_read_exact(f, n)).decode())
    if not isinstance(header, dict):
        raise ValueError("header is not a JSON object")
    metas = header.get("tensors") or []
    if metas and not allow_tensors:
        raise ValueError("unexpected tensor payload")
    out = {}
    for m in metas:
        if "offset" in m:
            if shm is None:
                raise ValueError("shared-memory tensor without a shared-memory file")
            out[m["name"]] = shm.tensor(m, device)
            continue
        buf = _read_exact(f, int(m["nbytes"]))
        t = torch.frombuffer(buf, dtype=torch.uint8).view(DTYPES[m["dtype"]]).reshape(m["shape"])
        out[m["name"]] = t.to(device) if device is not None else t
    return header, out


class _LazyLayers:
    """Read-only per-layer sequence; a layer's tensor is fetched from HERMES when first indexed."""

    def __init__(self, fetch, what, n):
        self._fetch, self._what, self._n = fetch, what, n

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(self._n))]
        if isinstance(i, bool) or not isinstance(i, int):
            raise TypeError("layer index must be an int")
        if i < 0:
            i += self._n
        return self._fetch(self._what, i)

    def __iter__(self):
        return (self[i] for i in range(self._n))


def _load_policy(path):
    spec = importlib.util.spec_from_file_location("hermes_memory_policy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "select_keep_indices", None)):
        raise RuntimeError("memory_policy.py must define select_keep_indices(ctx)")
    return mod


def _to_index_lists(keep):
    if not isinstance(keep, (list, tuple)):
        raise TypeError("select_keep_indices must return a list with one index sequence per layer")
    out = []
    for idx in keep:
        if isinstance(idx, torch.Tensor):
            if idx.dtype.is_floating_point or idx.dtype == torch.bool:
                raise TypeError("indices must be integers")
            idx = idx.reshape(-1).tolist()
        out.append([int(i) if isinstance(i, int) else _strict_int(i) for i in idx])
    return out


def _strict_int(i):
    if isinstance(i, bool) or not hasattr(i, "__index__"):
        raise TypeError("indices must be integers")
    return int(i.__index__())


def _probe(read_paths, write_dirs):
    """Isolation self-test: report which forbidden paths this process can read or write."""
    readable, writable = [], []
    for p in read_paths:
        try:
            with open(p, "rb") as fh:
                fh.read(1)
            readable.append(p)
        except OSError:
            pass
    for d in write_dirs:  # a directory: can we create a file in it? a file: can we open it for writing?
        try:
            if os.path.isdir(d):
                p = os.path.join(d, ".policy_worker_probe")
                with open(p, "wb") as fh:
                    fh.write(b"x")
                os.remove(p)
            else:
                os.close(os.open(d, os.O_WRONLY))
            writable.append(d)
        except OSError:
            pass
    print(json.dumps({"uid": os.getuid(), "readable": readable, "writable": writable}))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--probe":
        sep = sys.argv.index("--write")
        _probe(sys.argv[2:sep], sys.argv[sep + 1:])
        return
    fd_in, fd_out, policy_path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    shm = _ShmReader(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "-" else None
    fin = os.fdopen(fd_in, "rb", buffering=0)
    fout = os.fdopen(fd_out, "wb")
    sys.stdout = sys.stderr  # policy prints must not reach the protocol pipe
    policy = None
    while True:
        try:
            header, _ = recv(fin, allow_tensors=False)
        except EOFError:
            return
        device = torch.device(header["device"])
        try:
            if policy is None:
                policy = _load_policy(policy_path)
            nl = header["num_layers"]
            cache = {}

            def fetch(what, layer):
                if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < nl:
                    raise IndexError(f"layer {layer!r} out of range")
                if (what, layer) not in cache:  # each layer is sent at most once per call
                    send(fout, {"op": "get", "what": what, "layer": layer})
                    _, got = recv(fin, device=device, shm=shm)
                    cache[what, layer] = got["t"]
                return cache[what, layer]

            ctx = types.SimpleNamespace(
                attn_local=_LazyLayers(fetch, "local", nl),
                attn_global=_LazyLayers(fetch, "global", nl),
                attn_mixed=_LazyLayers(fetch, "mixed", nl),
                num_layers=nl, kv_size=header["kv_size"], visual_start_idx=header["visual_start_idx"],
                device=device, short_term_threshold=header["short_term_threshold"],
                long_term_threshold=header["long_term_threshold"],
                layer_lengths=list(header["layer_lengths"]), total_budget=header["total_budget"],
                keys=lambda l: fetch("keys", l), values=lambda l: fetch("values", l),
                positions=lambda l: fetch("positions", l),
            )
            keep = _to_index_lists(policy.select_keep_indices(ctx))
            send(fout, {"op": "result", "keep": keep})
        except Exception as e:  # reported to the guard as a candidate failure
            send(fout, {"op": "error", "msg": f"{type(e).__name__}: {e}"[:2000]})


if __name__ == "__main__":
    main()
