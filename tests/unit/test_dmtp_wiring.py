# SPDX-License-Identifier: Apache-2.0
"""HIBANA_PROPOSER=dmtp through the launcher, the CLI, the budget and the factory's checks (no model is loaded)."""
import argparse
import json

import pytest

from hibana.cache import spec_budget
from hibana.launch import preflight, settings as launch
from hibana.model import dmtp_draft
from hibana.model.qwen4 import config as qwen4
from hibana.proposers import factory
from tests.unit.test_dmtp_draft import tiny_config


@pytest.fixture
def env(tmp_path):
    return {"HOME": str(tmp_path), "HIBANA_CONFIG_FILE": str(tmp_path / "none.env")}


def resolve(env, profile=None, **extra):
    return launch.resolve("qwen4", profile, None, env={**env, "HIBANA_PROPOSER": "dmtp", **extra})


def test_dmtp_is_pinned_to_the_published_checkpoint():
    assert qwen4.DRAFT_PINS["dmtp"] == ("Piggy12/Qwen4-35B-A3B-dmtp", "dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe")
    assert factory.MAX_DEPTHS["dmtp"] == 7


@pytest.mark.parametrize("profile, depths", [("exact", ""), ("fast", "2:7,4:7")])
def test_qwen4_serves_dmtp_with_a_bf16_draft_eight_rows_and_dflash2s_expert_budget(env, profile, depths):
    s = resolve(env, profile)
    assert (s.proposer, s.spec, s.get("HIBANA_DRAFT_PRECISION"), s.get("HIBANA_SPEC_DEPTHS")) == ("dmtp", 7, "bf16", depths)
    assert s.get("HIBANA_ACCEPT_DEFAULT") == "off" and s.get("HIBANA_VERIFY_STATE") == "reconstruct"
    assert s.get("HIBANA_MOE_BUDGET") == ("24:64" if profile != "exact" else "")
    assert s.draft_checkpoint and not s.parallel_draft  # no far pages: only DFlash2 reads them
    pinned = preflight.pinned_snapshots(s)
    assert pinned[-1][1:] == qwen4.DRAFT_PINS["dmtp"]
    assert "pinned Piggy12/Qwen4-35B-A3B-dmtp@dfa64aa" in preflight.summary(s, {}, None)
    assert "--proposer dmtp" in " ".join(s.engine_args())


def test_dmtp_is_refused_where_it_is_not_served(env):
    with pytest.raises(ValueError, match="dmtp"):
        launch.resolve("flashnext", None, None, env={**env, "HIBANA_PROPOSER": "dmtp"})
    with pytest.raises(ValueError, match="dmtp"):
        resolve(env, HIBANA_SPEC="8")
    with pytest.raises(ValueError, match="dmtp"):
        launch.resolve("qwen4", None, None, env={**env, "HIBANA_PROPOSER": "dmtp", "HIBANA_KV_FORMAT": "fp8"}, tp=2)
    with pytest.raises(ValueError, match="FP8 draft"):
        resolve(env, HIBANA_DRAFT_PRECISION="fp8")
    assert resolve(env, HIBANA_SPEC="0").spec == 0  # no speculation: nothing of dmtp's applies


def test_the_default_qwen4_proposers_are_unchanged(env):
    assert [launch.resolve("qwen4", p, None, env=env).proposer for p in ("exact", "fast", "throughput")] == ["dflash2", "dflash2", "mtp"]
    assert launch.resolve("qwen4", "fast", None, env=env).get("HIBANA_DRAFT_PRECISION") == "fp8"


def test_spec_config_accepts_seven_drafts_and_a_draft_directory_and_no_fp8():
    assert spec_budget.SpecConfig("dmtp", 7).depth == 7
    assert spec_budget.SpecConfig("dmtp", 7, draft_dir="/some/dir").draft_dir == "/some/dir"
    for bad in (dict(depth=8), dict(depth=0), dict(draft_precision="fp8")):
        with pytest.raises(ValueError):
            spec_budget.SpecConfig("dmtp", **{"depth": 7, **bad})


def test_cli_offers_dmtp_and_checks_it_like_dflash2():
    from hibana import cli
    parser = cli.build_parser() if hasattr(cli, "build_parser") else None
    text = open(cli.__file__).read()
    assert text.count('choices=("mtp", "dflash2", "dspark", "dmtp")') == 2 and "('dflash2', 'dmtp')" in text
    del parser


def test_a_draft_directory_must_match_the_proposer(tmp_path):
    def directory(dmtp):
        d = tmp_path / ("dmtp" if dmtp else "dflash2")
        d.mkdir(exist_ok=True)
        cfg = tiny_config() if dmtp else {"architectures": ["DFlash2DraftModel"], "dflash_config": {"mask_token_id": 1}}
        (d / "config.json").write_text(json.dumps(cfg))
        (d / "model.safetensors").write_bytes(b"x")
        return d
    from hibana import target as targets
    qwen4_target = targets.get("qwen4")
    assert factory.draft_snapshot("dmtp", directory(True), qwen4_target) == tmp_path / "dmtp"
    assert factory.draft_snapshot("dflash2", directory(False), qwen4_target) == tmp_path / "dflash2"
    with pytest.raises(ValueError, match="DMTP drafter, not dflash2"):
        factory.draft_snapshot("dflash2", directory(True), qwen4_target)
    with pytest.raises(ValueError, match="DFlash2 drafter, not dmtp"):
        factory.draft_snapshot("dmtp", directory(False), qwen4_target)


def test_the_budget_adds_the_block_drafters_weights_rings_and_full_layer_pages(tmp_path, monkeypatch):
    snapshot = tmp_path / "draft"
    snapshot.mkdir()
    cfg = tiny_config(window=8)
    (snapshot / "config.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(factory, "draft_snapshot", lambda *a, **k: snapshot)
    sizes = {"draft": (1000, 100), "mtp": (4000, 400)}
    monkeypatch.setattr(spec_budget, "tensor_bytes", lambda path, prefix="": sizes["draft" if path == snapshot else "mtp"])
    from hibana.target import FLASHNEXT, Target
    monkeypatch.setattr(Target, "snapshot_dir", lambda self, cache_dir=None: tmp_path / "target")
    mtp_fixed, mtp_page = spec_budget.budget(spec_budget.SpecConfig("mtp", 7), 4, target=FLASHNEXT)
    fixed, page = spec_budget.budget(spec_budget.SpecConfig("dmtp", 7), 4, target=FLASHNEXT)
    kv_heads, head_dim = cfg["num_key_value_heads"], cfg["head_dim"]
    layer_row = 2 * kv_heads * head_dim * 2
    ring = ((4 + 1) * (8 + 8) + 4 * 8) * 2 * layer_row  # two sliding layers, window 8: rings with their block rows, scratch rows
    full_rows = (2 * 4 + 1) * 8 * layer_row  # the full layer's block rows and scratch rows
    assert page == mtp_page + layer_row  # the one full-attention layer's K/V per target page
    assert fixed - mtp_fixed == ring + full_rows + 1000 + 2 * 100 + 128 * 2**20
