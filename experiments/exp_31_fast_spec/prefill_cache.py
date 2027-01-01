"""Exp 31: on-disk cache of the 1M prefill (~90 s per 1M prompt on an H100; ~11 GPU-hours went to recomputing it).

FastSpecDecoder.from_prefill(..., prefill_cache=PrefillCache("bench", attn_tag=...)) stores the raw outputs of the
prefill forward and reloads them on a key match:
  * the 4-bit TurboKV codes + norms of the n prompt rows, every layer (~32 KB / token: ~34 GB at 1M),
  * the first generated token and the last prompt position's logits,
  * the last ev_obs prompt queries per layer (pre-RoPE q_proj rows), the input of index_evict, so the evicted draft
    view is rebuilt exactly (its time is reported separately as index_evict_s, as before) and one entry serves any
    draft-view config.
Everything after the forward (index_prompt, index_evict, start) runs as on a fresh prefill, so a reloaded decoder is
bit-identical to a fresh one (tests/test_exp31_prefill_cache.py).

Key = sha256 over: the set name ("bench" / "facts": separate keys by construction), the model config, a weight
fingerprint (parameter names / shapes / dtypes, so install_fp8 changes it, plus sampled bytes of the embedding and
LM head), the installed attention class and the caller's attn_tag (e.g. the bigger_bird.attention.attention.install config),
the source of the prefill code path (from_prefill, Bigger Bird turbo_kv / attention / fp8), the torch / transformers /
triton versions, the GPU name, bits / position_offset / ev_obs, and the prompt ids. The prompt ids already pin the
tokenizer; the tokenizer name is folded in too when given.

Layout: {root}/{set}/{key}/meta.pt + layer_000.pt ...; written to a temp dir, then renamed (atomic, so a crashed or
concurrent writer never leaves a partial entry). Root: $BB_PREFILL_CACHE or /scratch/dwjj/cache/exp31_prefill.
"""
import hashlib
import inspect
import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

CACHE_ROOT = os.environ.get("BB_PREFILL_CACHE", "/scratch/dwjj/cache/exp31_prefill")
FORMAT = 1
IO_THREADS = 8


PREFILL_ROOTS = ("bigger_bird.attention.turbo_kv", "bigger_bird.attention.attention", "bigger_bird.runtime.fp8")
_IMPORT = re.compile(r"^\s*(?:from\s+(bigger_bird(?:\.\w+)+)\s+import|import\s+(bigger_bird(?:\.\w+)+))",
                     re.M)


def prefill_sources(roots=PREFILL_ROOTS):
    """The prefill path's modules: the roots plus every bigger_bird.* module they import, transitively
    (source scan, nothing imported: fp8 needs triton). E.g. bigger_bird.attention.attention -> bigger_bird.kernels.bigger_bird_flash(_ref),
    bigger_bird.attention.turbo_kv -> bigger_bird.kernels.turbo_decode."""
    import importlib.util
    seen, todo, out = set(), list(roots), {}
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.origin or not spec.origin.endswith(".py"):
            out[name] = None
            continue
        src = Path(spec.origin).read_bytes()
        out[name] = src
        todo += [a or b for a, b in _IMPORT.findall(src.decode(errors="replace"))]
    return dict(sorted(out.items()))


LEGACY_FROM_PREFILL = Path(__file__).with_name("prefill_cache_legacy_from_prefill.txt")


def _src_hash(h, legacy=False):
    """_prefill_forward + prefill_sources(): the code that produces the cached outputs. from_prefill is glue around
    them (capacity, decoder construction, index_prompt / index_evict / start run after a load too), so it is no
    longer hashed. Entries saved before 2026-12-19 15:40 hashed it too: legacy=True rebuilds that key from the
    from_prefill source they were saved with (LEGACY_FROM_PREFILL), so _load can migrate them (rename) instead of
    recomputing ~60 1M-class prefills. Delete the legacy path once no legacy entries remain."""
    from experiments.exp_31_fast_spec import fast_spec
    if legacy:
        h.update(LEGACY_FROM_PREFILL.read_text().encode())
    h.update(inspect.getsource(fast_spec.FastSpecDecoder._prefill_forward).encode())
    for name, src in prefill_sources().items():
        h.update(name.encode() + (src if src is not None else b"missing"))


def _versions():
    import transformers
    try:
        import triton
        tv = triton.__version__
    except ImportError:
        tv = None
    return {"torch": str(torch.__version__), "transformers": str(transformers.__version__), "triton": tv and str(tv), "format": FORMAT}


def _weights_fingerprint(h, model):
    sd = model.state_dict()
    for name, t in sd.items():
        h.update(f"{name}:{tuple(t.shape)}:{t.dtype}".encode())
    for t in (model.get_input_embeddings().weight, model.lm_head.weight):
        x = t.detach().reshape(-1)[:65536].contiguous().cpu()
        h.update(x.view(torch.uint8).numpy().tobytes())


class PrefillCache:
    def __init__(self, set_name, attn_tag=None, tokenizer=None, root=None, enabled=True, save=True, async_save=False):
        if set_name not in ("bench", "facts", "test"):
            raise ValueError("set_name must be 'bench', 'facts' or 'test'")
        self.set_name, self.attn_tag, self.tokenizer = set_name, attn_tag, tokenizer
        self.root = Path(root or CACHE_ROOT) / set_name
        self.enabled, self.save_new = enabled, save
        self._model_hash = {}
        self._legacy = {}                                # key -> the pre-15:40 key of the same entry
        self.last = {}                                   # what the last from_prefill did: hit, load_s, save_s, key
        self.async_save, self._pending = async_save, None
        self._writer = ThreadPoolExecutor(1) if async_save else None

    def _model_part(self, model, legacy=False):
        mid = (id(model), legacy)
        if mid not in self._model_hash:
            h = hashlib.sha256()
            h.update(model.config.to_json_string(use_diff=False).encode())
            _weights_fingerprint(h, model)
            _src_hash(h, legacy=legacy)
            h.update(json.dumps(_versions(), sort_keys=True).encode())
            dev = model.lm_head.weight.device
            h.update((torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu").encode())
            self._model_hash[mid] = h.hexdigest()
        return self._model_hash[mid]

    def key(self, model, input_ids, *, bits, position_offset, ev_obs):
        k = self._key(model, input_ids, bits=bits, position_offset=position_offset, ev_obs=ev_obs)
        if LEGACY_FROM_PREFILL.exists():
            self._legacy[k] = self._key(model, input_ids, bits=bits, position_offset=position_offset, ev_obs=ev_obs,
                                        legacy=True)
        return k

    def _key(self, model, input_ids, *, bits, position_offset, ev_obs, legacy=False):
        h = hashlib.sha256()
        h.update(self.set_name.encode())
        h.update(self._model_part(model, legacy=legacy).encode())
        attn = model.model.layers[0].self_attn
        h.update(f"{type(attn).__module__}.{type(attn).__name__}".encode())
        h.update(json.dumps(self.attn_tag, sort_keys=True, default=str).encode())
        h.update(str(self.tokenizer).encode())
        h.update(f"bits={bits}:pos={position_offset}:ev_obs={ev_obs}".encode())
        h.update(input_ids.detach().reshape(-1).to("cpu", torch.int64).numpy().tobytes())
        return h.hexdigest()[:40]

    # ------------------------------------------------------------------------------------------------- disk
    def load(self, key, layers):
        """_load; an unreadable entry counts as a miss (warned), never an error."""
        try:
            return self._load(key, layers)
        except Exception as e:                                          # noqa: BLE001
            print(f"[prefill_cache] load {key} failed ({type(e).__name__}: {e}); recomputing", flush=True)
            return None

    def save(self, key, layers, n, first, logits, qcap):
        """_save; a failed save (disk full, quota) is warned and skipped, never an error."""
        try:
            return self._save(key, layers, n, first, logits, qcap)
        except Exception as e:                                          # noqa: BLE001
            print(f"[prefill_cache] save {key} failed ({type(e).__name__}: {e}); continuing", flush=True)
            return False

    def _load(self, key, layers):
        """Fill `layers` (TurboLayer list, GPU buffers with capacity >= n) from entry `key`. Returns (n, first,
        logits, qcap dict) or None on a miss."""
        d = self.root / key
        old = self.root / self._legacy[key] if key in self._legacy else None
        if self.enabled and not (d / "meta.pt").exists() and old is not None and (old / "meta.pt").exists():
            try:
                os.rename(old, d)                                       # migrate a pre-15:40 entry (same content)
                print(f"[prefill_cache] migrated legacy entry {old.name} -> {key}", flush=True)
            except OSError as e:
                print(f"[prefill_cache] legacy migrate failed ({e})", flush=True)
        if not self.enabled or not (d / "meta.pt").exists():
            return None
        meta = torch.load(d / "meta.pt", map_location="cpu", weights_only=True)
        n = int(meta["n"])
        if meta["n_layers"] != len(layers):
            return None
        read = lambda i: torch.load(d / f"layer_{i:03d}.pt", map_location="cpu", weights_only=True)
        with ThreadPoolExecutor(IO_THREADS) as ex:                     # parallel Lustre reads, in-order H2D copies
            futs = {i: ex.submit(read, i) for i in range(min(IO_THREADS, len(layers)))}
            for i, layer in enumerate(layers):
                x = futs.pop(i).result()
                if i + IO_THREADS < len(layers):
                    futs[i + IO_THREADS] = ex.submit(read, i + IO_THREADS)
                for name in ("kc", "kn", "vc", "vn"):
                    getattr(layer, name)[:, :n].copy_(x[name])
                layer.n = n
                del x
        dev = layers[0].kc.device
        qcap = {i: q.to(dev) for i, q in enumerate(meta["qcap"])}
        return n, int(meta["first"]), meta["logits"].to(dev), qcap

    def _save(self, key, layers, n, first, logits, qcap):
        """Device -> host copies now (the prompt rows are never rewritten by decoding, but the caller may free the
        decoder); the disk write runs inline, or in the background with async_save (one pending write at a time:
        a new save first waits for the previous one; flush() waits for the last)."""
        if not (self.enabled and self.save_new) or (self.root / key / "meta.pt").exists():
            return False
        host = [{name: getattr(layer, name)[:, :n].contiguous().cpu() for name in ("kc", "kn", "vc", "vn")}
                for layer in layers]
        meta = {"n": n, "n_layers": len(layers), "first": int(first), "logits": logits.float().cpu(),
                "qcap": [qcap[i].cpu() for i in range(len(layers))], "versions": _versions(),
                "set": self.set_name, "attn_tag": json.dumps(self.attn_tag, default=str),
                "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        if self.async_save:
            self.flush()
            self._pending = self._writer.submit(self._write_logged, key, host, meta)
            return True
        return self._write(key, host, meta)

    def flush(self):
        """Wait for a pending background write (async_save)."""
        if self._pending is not None:
            self._pending.result()
            self._pending = None

    def _write_logged(self, key, host, meta):
        try:
            return self._write(key, host, meta)
        except Exception as e:                                          # noqa: BLE001
            print(f"[prefill_cache] background save {key} failed ({type(e).__name__}: {e})", flush=True)
            return False

    def _write(self, key, host, meta):
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f".{key}.tmp.{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        try:
            with ThreadPoolExecutor(IO_THREADS) as ex:
                for f in [ex.submit(torch.save, x, tmp / f"layer_{i:03d}.pt") for i, x in enumerate(host)]:
                    f.result()
            torch.save(meta, tmp / "meta.pt")
            try:
                tmp.rename(self.root / key)
            except OSError:                              # another writer won the race: keep theirs
                shutil.rmtree(tmp, ignore_errors=True)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return True
