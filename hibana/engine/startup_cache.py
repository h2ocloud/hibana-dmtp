"""Values a server measures at startup the same way every time from the same build, model and settings (the verify
costs, `SpecDecoder.measure_costs`), kept on disk under $HIBANA_RESULTS/startup/<kind>/ so a restart loads them instead
(`HIBANA_RESULTS` unset: nothing is kept).

A record is named by a hash of its identity and holds the identity itself; it is used only when that matches exactly,
so a stale record is never read: the build identity covers every file of the package, the installed distributions,
the GPU, its driver and CUDA, and the caller adds the model, the draft, the shapes and the settings. A missing,
partial or unreadable record is a miss: the caller measures again and the store replaces the record. Records are
written to a temporary file and renamed into place, so a reader never sees half of one. Delete the directory to
measure everything again."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import secrets
import sysconfig
from functools import lru_cache
from pathlib import Path

import torch

# Settings that place files or admit requests and leave every startup value alone: they stay out of the identity so
# changing them keeps the records. Any other setting, including one added later, is part of it.
RUN_ONLY = frozenset({"results", "model_alias", "max_queued", "reasoning_effort", "w3_warning", "exit_on_failure", "host_floor_gib",
                      "kv_pool_tokens", "traces", "traces_max_mib", "ssd", "ssd_gib", "ssd_dir", "ssd_trace",
                      "ssd_writers", "ssd_block_tokens", "ssd_staging_mib", "ssd_chunk_mib"})


def tree_hash(root: Path) -> str:
    """Every file under `root` but compiled bytecode, by path and content."""
    h = hashlib.sha256()
    for p in sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        data = p.read_bytes()
        h.update(f"{p.relative_to(root)}\0{len(data)}\0".encode() + data)
    return h.hexdigest()[:20]


def build_identity() -> dict:
    """The code and the machine: every file of the hibana package (Python and kernel sources), the installed
    distributions with their versions, the GPU, its driver and the CUDA PyTorch was built with (a copy: callers
    may change theirs)."""
    return dict(_build_identity())


@lru_cache(maxsize=1)
def _build_identity() -> dict:
    # the environment's own site-packages only: the default search follows sys.path, which holds the working directory
    # under `python -m`, so a checkout's hibana.egg-info would make the key depend on where the server started
    site = sorted({sysconfig.get_paths()[k] for k in ("purelib", "platlib")})
    packages = "\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions(path=site)))
    try:
        driver = (Path("/proc/driver/nvidia/version").read_text().splitlines() or ["unknown"])[0]
    except OSError:
        driver = "unknown"
    gpu = {}
    if torch.cuda.is_available():
        gpu = {"gpu": torch.cuda.get_device_name(), "capability": ".".join(map(str, torch.cuda.get_device_capability()))}
    return {"source": tree_hash(Path(__file__).resolve().parents[1]),
            "packages": hashlib.sha256(packages.encode()).hexdigest()[:20],
            "torch": torch.__version__, "cuda": torch.version.cuda, "driver": driver, **gpu}


def settings_identity() -> dict:
    """Every installed setting but the RUN_ONLY ones."""
    from hibana.engine.config import current
    return {k: v for k, v in current().describe().items() if k not in RUN_ONLY}


def _canonical(identity: dict) -> str:
    return json.dumps(identity, sort_keys=True, default=repr)


def path(kind: str, identity: dict) -> Path | None:
    """Where the record of `kind` with this identity lives, or None when nothing is kept."""
    from hibana.engine.config import current
    root = current().results
    if not root:
        return None
    return Path(root) / "startup" / kind / (hashlib.sha256(_canonical(identity).encode()).hexdigest()[:24] + ".json")


def load(kind: str, identity: dict):
    """The payload stored under exactly this identity, or None."""
    p = path(kind, identity)
    if p is None:
        return None
    try:
        record = json.loads(p.read_text())
        if record["identity"] == json.loads(_canonical(identity)):
            return record["payload"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def store(kind: str, identity: dict, payload) -> Path | None:
    """Keep `payload` under this identity; an unwritable directory keeps nothing."""
    p = path(kind, identity)
    if p is None:
        return None
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")  # two containers may share HIBANA_RESULTS as pid 1
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({"identity": json.loads(_canonical(identity)), "payload": payload}))
        os.replace(tmp, p)
    except OSError:
        return None
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return p
