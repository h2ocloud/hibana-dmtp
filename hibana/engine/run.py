"""CLI drivers for generation and profiling (`hibana dev generate`, `hibana dev profile`) and the loader the profilers share."""

from __future__ import annotations

import time
from pathlib import Path

import torch

from hibana.engine.executor import Executor
from hibana.engine.sampler import SamplingParams
from hibana.model.qwen38 import Qwen38
from hibana.engine.prompts import read_prompts
from hibana.tokenizer import SnapshotTokenizer

def _load(graphs: bool = True, spec: int = 0) -> tuple[Qwen38, Executor, SnapshotTokenizer]:
    from hibana import target as targets
    from hibana.engine.config import current
    cfg = current()
    target = targets.get(cfg.target)
    snap = target.snapshot_dir()
    print(f"loading {target.model_id}@{target.model_revision[:8]} ({target.name})")
    model = targets.load_model(target, snap)
    spec_config = None
    if spec:
        from hibana.cache.spec_budget import SpecConfig
        spec_config = SpecConfig("mtp", spec, cfg.bench_verify_state, "bf16", None)  # reserve the verify/draft budget in the pool plan
    ex = Executor(model, log=print, spec_config=spec_config)  # a spec_config enables speculation itself
    if graphs:
        started = time.perf_counter()
        ex.capture_graphs()
        print(f"  graphs captured in {time.perf_counter() - started:.1f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated")
    started = time.perf_counter()
    ex.warmup()
    print(f"  warmup {time.perf_counter() - started:.1f}s")
    ex.enable_ssd_tier(log=print)
    ex.timing = True  # CLI benchmarks report synchronized prefill/decode wall time
    return model, ex, target.tokenizer(snap)


def generate_cli(prompts_path: str, name: str, max_new_tokens: int, temperature: float, graphs: bool = True) -> int:
    prompts = read_prompts(Path(prompts_path))
    model, ex, tok = _load(graphs)
    req = ex.generate(prompts[name], SamplingParams(max_new_tokens=max_new_tokens, temperature=temperature))
    text = tok.decode(req.output_ids)
    print(f"[{name}] prefill {req.prefill_seconds:.2f}s for {len(req.prompt_ids)} tokens; "
          f"{len(req.output_ids)} tokens in {req.decode_seconds:.2f}s ({(len(req.output_ids) - 1) / max(1e-9, req.decode_seconds):.2f} tok/s); finish={req.finish_reason}")
    print(f"  ids: {req.output_ids}")
    print(f"  text: {text!r}")
    return 0


def profile_cli(prompts_path: str, name: str, mode: str, steps: int = 8, top: int = 30) -> int:
    """Kernel-level time breakdown of prefill and/or one decode step (eager)."""
    prompts = read_prompts(Path(prompts_path))
    model, ex, tok = _load(graphs=False)
    for m in (("prefill", "decode") if mode == "both" else (mode,)):
        _profile_one(ex, prompts[name if m == "prefill" else "rand128"], m, steps, top)
    return 0


def _profile_one(ex, ids, mode, steps, top):
    from torch.profiler import ProfilerActivity, profile

    params = SamplingParams(max_new_tokens=steps + 1, ignore_eos=True)
    if mode == "prefill":
        req = ex.admit(ids, params)
        ex.prefill(req)  # warm
        ex.release(req)
        ex.flush_cache()  # measure a cold prefill, not a prefix-cache hit on the warm run
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            req = ex.admit(ids, params)
            ex.prefill(req)
            torch.cuda.synchronize()
        ex.release(req)
        print(f"prefill T={len(ids)}: {req.prefill_seconds * 1000:.1f} ms")
    else:
        req = ex.admit(ids, params)
        ex.prefill(req)
        for _ in range(2):
            ex.decode_step([req])
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            t0 = time.perf_counter()
            for _ in range(steps):
                ex.decode_step([req])
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        ex.release(req)
        print(f"decode batch 1: {1000 * dt / steps:.1f} ms/step eager over {steps} steps")
    rows = []
    for e in prof.key_averages():
        if e.device_time_total > 0 and e.self_device_time_total > 0:
            rows.append((e.self_device_time_total, e.count, e.key))
    rows.sort(reverse=True)
    total = sum(r[0] for r in rows)
    div = steps if mode == "decode" else 1
    print(f"  total GPU kernel time {total / 1000 / div:.1f} ms per {'step' if mode == 'decode' else 'prefill'}; top {top} kernels:")
    print(f"  {'ms':>8} {'count':>7}  kernel")
    for t, c, k in rows[:top]:
        print(f"  {t / 1000 / div:8.2f} {c // div:7d}  {k[:110]}")
