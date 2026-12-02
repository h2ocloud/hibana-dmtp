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
    builds.start(None, None)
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
    builds.start(None, None)
    builds.wait()
    (cmd, kw), = calls
    assert cmd[0] == sys.executable and cmd[-2:] == ["hibana.kernels.w3", "_module"] and kw["start_new_session"]


def test_each_target_builds_what_its_settings_use():
    def names(target, **env):
        cfg = EngineConfig.from_env({k: str(v) for k, v in env.items()})
        return {f"{f.__module__}.{f.__qualname__}" for f in builds.needed(targets.get(target), cfg)}
    assert names("inkling") == {"hibana.kernels.inkling._module"}
    assert "hibana.kernels.w3._module" in names("inkling", HIBANA_W3_DECODE=1)
    assert "hibana.kernels.kv_copy.module" in names("qwen38", HIBANA_SSD=1)
    assert "hibana.kernels.kv_copy.module" not in names("qwen38")
    assert "hibana.kernels.nemotron_moe._module" in names("nemotron")
