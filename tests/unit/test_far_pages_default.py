"""Whether a DFlash2 draft reads far pages (proposers/parallel.far_pages): HIBANA_DRAFT_PAGES unset turns them on where
they apply, on one Spark; 1 requires them; 0 turns them off."""

from types import SimpleNamespace

import pytest

from hibana.engine.config import EngineConfig
from hibana.proposers import parallel

DRAFT = {'layer_types': ['sliding_attention'] * 5, 'rope_parameters': {'rope_type': 'default', 'rope_theta': 1e6}}


@pytest.fixture
def one_spark(monkeypatch):
    tp = SimpleNamespace(size=1)
    monkeypatch.setattr('hibana.distributed.get_tp_info', lambda: tp)
    monkeypatch.setattr('hibana.cache.ssd_store.memory_backed', lambda path: None)
    return tp


def target(family):
    return SimpleNamespace(family=family)


@pytest.mark.parametrize('value, expected', [(None, None), ('', None), ('1', True), ('0', False)])
def test_the_setting_has_three_states(value, expected):
    env = {} if value is None else {'HIBANA_DRAFT_PAGES': value}
    assert EngineConfig.from_env(env).draft_pages is expected


def test_unset_turns_them_on_where_they_apply(one_spark):
    cfg = EngineConfig()
    for family in parallel.PAGE_TARGETS:
        assert parallel.far_pages(cfg, DRAFT, target(family), cuda=True)
    assert not parallel.far_pages(cfg, DRAFT, target('nemotron'), cuda=True)  # no queries returned: quietly off
    assert not parallel.far_pages(cfg, DRAFT, target('qwen38'), cuda=False)
    assert not parallel.far_pages(cfg, {**DRAFT, 'layer_types': ['full_attention'] * 5}, target('qwen38'), cuda=True)
    assert not parallel.far_pages(cfg, {**DRAFT, 'rope_parameters': {'rope_type': 'yarn'}}, target('qwen38'), cuda=True)
    one_spark.size = 2  # not run on two Sparks: off unless asked for
    assert not parallel.far_pages(cfg, DRAFT, target('qwen38'), cuda=True)
    assert parallel.far_pages(cfg.replace(draft_pages=True), DRAFT, target('qwen38'), cuda=True)


def test_one_requires_them_and_zero_turns_them_off(one_spark):
    on, off = EngineConfig().replace(draft_pages=True), EngineConfig().replace(draft_pages=False)
    with pytest.raises(ValueError, match='HIBANA_DRAFT_PAGES needs a target'):
        parallel.far_pages(on, DRAFT, target('nemotron'), cuda=True)
    assert not parallel.far_pages(off, DRAFT, target('qwen38'), cuda=True)


def test_a_memory_backed_directory_turns_them_off(monkeypatch, one_spark):
    monkeypatch.setattr('hibana.cache.ssd_store.memory_backed', lambda path: 'tmpfs')
    assert not parallel.far_pages(EngineConfig(), DRAFT, target('qwen38'), cuda=True)
    with pytest.raises(ValueError, match='NVMe'):
        parallel.far_pages(EngineConfig().replace(draft_pages=True), DRAFT, target('qwen38'), cuda=True)
