"""kernels/builds.py: the extensions a target uses compile in child processes while the weights load, the server
loading each at its first use as before; `wait` returns once they are done."""
import os
import subprocess
import sys
import textwrap
import time

from hibana import target as targets
from hibana.engine.config import EngineConfig
from hibana.kernels import builds


def test_a_child_builds_each_needed_extension_without_loading_it_in_the_server(tmp_path, monkeypatch):
    """The child calls the loader (torch builds and caches the extension there); the server's own cache stays empty,
    so it loads the module at first use as before, after the pool plan."""
    (tmp_path / "fake_ext.py").write_text(textwrap.dedent(f"""
        import functools, os, time
        @functools.cache
        def module():
            time.sleep(0.3)
            open({str(tmp_path / "built")!r}, "w").write(str(os.getpid()))
            return object()
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    import fake_ext
    monkeypatch.setattr(builds, "needed", lambda *a, **k: [fake_ext.module])
    started = time.monotonic()
    builds.start(None, EngineConfig())
    assert time.monotonic() - started < 0.2  # the caller goes on loading weights
    builds.wait()
    assert int((tmp_path / "built").read_text()) != os.getpid()
    assert fake_ext.module.cache_info().currsize == 0


def test_children_run_in_their_own_session(monkeypatch):
    """A Ctrl-C or stop of the server's process group must not kill a build mid-way (torch's lock file would stay)."""
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append((cmd, kw)))
    from hibana.kernels import w3
    monkeypatch.setattr(builds, "needed", lambda *a, **k: [w3._module])
    builds.start(None, EngineConfig(cuda_arch="12.0"))
    builds.wait()
    (cmd, kw), = calls
    assert cmd[0] == sys.executable and cmd[-2:] == ["hibana.kernels.w3", "_module"] and kw["start_new_session"]
    assert kw["env"]["HIBANA_CUDA_ARCH"] == "12.0"  # the server's arch, whatever the child's environment says


def test_wait_logs_only_a_wait_worth_noting(monkeypatch):
    lines = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: time.sleep(0.6))
    from hibana.kernels import w3
    monkeypatch.setattr(builds, "needed", lambda *a, **k: [w3._module])
    builds.start(None, EngineConfig())
    assert builds.wait(lines.append) > 0.5 and lines and "hibana.kernels.w3" in lines[0]
    assert builds.wait(lines.append) < 0.5 and len(lines) == 1  # nothing left: no line


def test_each_target_builds_what_its_settings_use():
    def names(target, **env):
        cfg = EngineConfig.from_env({k: str(v) for k, v in env.items()})
        return {f"{f.__module__}.{f.__qualname__}" for f in builds.needed(targets.get(target), cfg)}
    assert names("inkling") == {"hibana.kernels.inkling._module"}
    assert "hibana.kernels.w3._module" in names("inkling", HIBANA_W3_DECODE=1)
    assert "hibana.kernels.kv_copy.module" in names("qwen38", HIBANA_SSD=1)
    assert "hibana.kernels.kv_copy.module" not in names("qwen38")
    assert "hibana.kernels.nemotron_moe._module" in names("nemotron")
    assert "hibana.kernels.iq2_moe._module" in names("bolt", HIBANA_BOLT_EXPERTS="fp8")
    assert "hibana.kernels.iq2_moe._module" not in names("bolt")  # b12x experts


def test_flashnext_builds_by_trunk_and_spark_count():
    def names(tp=1, **env):
        cfg = EngineConfig.from_env({k: str(v) for k, v in env.items()})
        return {f"{f.__module__}.{f.__qualname__}" for f in builds.needed(targets.get("flashnext"), cfg, tp)}
    assert {"hibana.kernels.fp8_gemv_cuda._module", "hibana.model.flashnext.ple._native"} <= names()
    assert "hibana.kernels.fp8_gemv_cuda._module" not in names(HIBANA_FLASHNEXT_TRUNK="bf16")  # TrunkLinear in BF16
    assert "hibana.model.flashnext.ple._native" not in names(tp=2)  # two Sparks keep the PLE table on the device
    assert "hibana.model.flashnext.ple._native" in names(tp=2, HIBANA_PLE_RESIDENT=0)


def test_speculation_decides_the_draft_kernels():
    def names(target, **env):
        cfg = EngineConfig.from_env({k: str(v) for k, v in env.items()})
        return {f"{f.__module__}.{f.__qualname__}" for f in builds.needed(targets.get(target), cfg)}
    w3, gdn = "hibana.kernels.w3._module", "hibana.kernels.gdn_verify.module"
    # the 3-bit kernels: the 3-bit decode, or a 2/3-bit draft head, which only the MTP proposer drafts through
    assert w3 in names("nemotron", HIBANA_SPEC=3, HIBANA_PROPOSER="mtp", HIBANA_DRAFT_HEAD="w2")
    assert w3 not in names("nemotron", HIBANA_SPEC=0, HIBANA_PROPOSER="mtp", HIBANA_DRAFT_HEAD="w2")
    assert w3 not in names("flashnext", HIBANA_SPEC=9, HIBANA_PROPOSER="dflash2", HIBANA_DRAFT_HEAD="w2")
    assert w3 in names("qwen38", HIBANA_SPEC=0, HIBANA_W3_DECODE=1)
    # the 27B's FP32 recurrent-state verify kernel: only when the server speculates (a tool leaves HIBANA_SPEC unset)
    assert gdn in names("qwen38", HIBANA_SPEC=15)
    assert gdn not in names("qwen38", HIBANA_SPEC=0) and gdn not in names("qwen38")
    assert gdn not in names("qwen38", HIBANA_SPEC=15, HIBANA_SSM_STATE="int8")
    assert "hibana.kernels.verify_attn_cuda.module" in names("qwen38", HIBANA_KV_FORMAT="nvfp4")
    assert "hibana.kernels.verify_attn_cuda.module" not in names("qwen38", HIBANA_KV_FORMAT="nvfp4", HIBANA_VERIFY_ATTENTION="fa2")
