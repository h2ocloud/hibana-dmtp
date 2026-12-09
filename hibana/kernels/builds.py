"""First-use kernel builds, started while the weights load.

The CUDA extensions under `kernels/csrc` build on their first use (`torch.utils.cpp_extension.load`, named by a hash
of their sources), so the first start after a source change, or on an empty TORCH_EXTENSIONS_DIR, compiles them one
after another behind the weight load. `start` compiles the ones the served target will use in child processes, in
parallel and during the load; the server then loads each at its first use as before, finding it built (or waiting on
torch's lock file for a build still running). A child, not a thread of the server: loading the 27B's three modules
takes 0.9 GiB, which the pool plan would count as gone beside the first-use allowance it already keeps for them; and
a child in its own session finishes its build when the server is stopped, where a killed build leaves the lock behind.
So a server (or a tool calling `target.load_model`) that exits before `wait` leaves its children to finish their builds
in the background: the next start finds them built. A child compiles for the server's own HIBANA_CUDA_ARCH, which it
is given whatever its environment says (the build directory is keyed by the sources alone).
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

_builds: list[threading.Thread] = []


def needed(target, cfg, tp_size: int = 1) -> list:
    """The extension loaders serving `target` under `cfg` calls at its first uses. A loader missing here still builds
    at its first use, as before; one listed that the target never calls only costs its build."""
    from hibana.kernels import fp8_gemv_cuda, gdn_verify, inkling, iq2_moe, kv_copy, nemotron_moe, verify_attn_cuda, w3
    spec = cfg.spec not in (None, "", "0")  # the server installs its resolved depth; None: a tool without speculation
    loaders = []
    if target.family == "inkling":
        loaders.append(inkling._module)
    if target.name == "nemotron":
        loaders.append(nemotron_moe._module)
        if not cfg.w3_decode or (spec and cfg.proposer in ("mtp", "dmtp")):  # the FP8 trunk's decode rows, or the MTP layer's
            loaders.append(fp8_gemv_cuda._module)
    if target.name == "bolt" and cfg.bolt_experts == "fp8":
        loaders.append(iq2_moe._module)
    if target.family == "flashnext":
        from hibana.model.flashnext import ple
        if cfg.flashnext_trunk == "fp8":  # the FP8 trunk's decode rows (TrunkLinear); a BF16 trunk never calls it
            loaders.append(fp8_gemv_cuda._module)
        if tp_size == 1 or cfg.ple_resident == "0":  # two Sparks hold the PLE table in device memory
            loaders.append(ple._native)
    if cfg.w3_decode or (spec and cfg.proposer in ("mtp", "dmtp") and cfg.draft_head != "fp8"):  # 3-bit decode, or an MTP 2/3-bit draft head
        loaders.append(w3._module)
    if target.family == "qwen38" and cfg.ssm_state == "fp32" and spec:
        loaders.append(gdn_verify.module)
    if target.family == "qwen38" and cfg.kv_format == "nvfp4" and cfg.verify_attention == "auto":
        loaders.append(verify_attn_cuda.module)
    if cfg.ssd:
        loaders.append(kv_copy.module)
    return loaders


def _build(loader, arch: str) -> None:
    # a failed build is left to the first use, which builds again and raises the compiler's error as before
    subprocess.run([sys.executable, "-c", "import importlib, sys; getattr(importlib.import_module(sys.argv[1]), sys.argv[2])()",
                    loader.__module__, loader.__qualname__], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, start_new_session=True, check=False, env=_child_env(arch))


def _child_env(arch: str) -> dict:
    """The server's environment with its own CUDA arch: the child's loader reads the arch from there."""
    env = dict(os.environ)
    env.update(HIBANA_CUDA_ARCH=arch)
    return env


def start(target, cfg, tp_size: int = 1) -> None:
    """Compile what `needed` lists, each in a child process, while the caller loads the weights."""
    for loader in needed(target, cfg, tp_size):
        thread = threading.Thread(target=_build, args=(loader, cfg.cuda_arch), name=f"build {loader.__module__}", daemon=True)
        thread.start()
        _builds.append(thread)


def wait(log=None) -> float:
    """Wait for the builds `start` began; returns the seconds waited (logged past half a second). The pool plan sizes
    the pools from MemAvailable, which compilers still running would lower: on a cold start Inkling's KV pool came out
    7% smaller and the 27B's 3% while nvcc ran."""
    started = time.perf_counter()
    running = [t.name.removeprefix("build ") for t in _builds if t.is_alive()]
    while _builds:
        _builds.pop().join()
    waited = time.perf_counter() - started
    if log is not None and waited > 0.5:
        log(f"  waited {waited:.1f}s for kernel builds: {', '.join(running)}")
    return waited
