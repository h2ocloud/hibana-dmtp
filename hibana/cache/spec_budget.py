"""Prospective speculation costs, evaluated before optional target cache sizing."""
from dataclasses import dataclass
import json
import struct

from hibana.target import DEFAULT_TARGET

GIB = 2**30


@dataclass(frozen=True)
class SpecConfig:
    name: str = 'mtp'
    depth: int = 3
    state_strategy: str = 'snapshots'
    draft_precision: str = 'bf16'
    draft_dir: str | None = None  # a trained DFlash2 checkpoint directory instead of the pinned snapshot

    def __post_init__(self):
        from hibana.proposers.factory import MAX_DEPTHS
        if type(self.depth) is not int or not 1 <= self.depth <= MAX_DEPTHS.get(self.name, 0):
            raise ValueError('unsupported proposer/depth')
        if self.state_strategy not in ('snapshots', 'reconstruct'):
            raise ValueError('unsupported verify state strategy')
        if self.draft_dir is not None and self.name not in ('dflash2', 'dmtp'):
            raise ValueError('a draft directory applies to parallel drafts only')
        if self.draft_precision not in ('bf16', 'fp8') or (self.draft_precision == 'fp8' and self.name != 'dflash2'):
            raise ValueError('FP8 draft precision requires a parallel draft')


def tensor_bytes(snapshot, prefix=''):
    """Safetensors headers only: no tensor materialization or backend import."""
    total, largest = 0, 0
    shards = sorted(snapshot.glob('*.safetensors'))
    if not shards:
        raise FileNotFoundError(f'no *.safetensors under {snapshot}: download the pinned checkpoint into the model cache')
    for shard in shards:
        with shard.open('rb') as stream:
            header = json.loads(stream.read(struct.unpack('<Q', stream.read(8))[0]))
        for name, value in header.items():
            if name == '__metadata__' or not name.startswith(prefix):
                continue
            left, right = value['data_offsets']
            total += right - left
            largest = max(largest, right - left)
    if not total:
        raise ValueError('empty draft checkpoint budget')
    return total, largest


def verify_bytes(batch, steps, strategy, target=None):
    t = target or DEFAULT_TARGET
    layers = len(t.gdn_layer_ids)
    ssm = layers * batch * t.linear_num_value_heads * t.linear_value_head_dim * t.linear_key_head_dim * 4
    conv = layers * batch * steps * t.conv_dim * t.conv_state_len * 2
    if strategy == 'snapshots':
        return ssm * steps + conv
    if t.recurrence == 'mamba2':  # kernels/mamba2.AcceptedState: x | B | C, dt and exp(dt A), the verified positions
        return layers * batch * steps * (t.conv_dim * 2 + t.linear_num_value_heads * 2 * 4) + batch * steps * 4 + conv
    compact = layers * batch * steps * ((t.linear_num_key_heads * t.linear_key_head_dim + t.linear_num_value_heads * t.linear_value_head_dim) * 2
                                        + t.linear_num_value_heads * 2 * 4)
    return compact + conv


def budget(spec, batch, *, cache_slots=96, target=None):
    """Return fixed future bytes and extra bytes per target KV page.

    Header-derived weights, exact persistent tensor shapes, plus explicit
    bounded load/graph/activation reserves. Reserves are not claimed allocations.
    """
    t = target or DEFAULT_TARGET
    fixed = verify_bytes(batch, spec.depth + 1, spec.state_strategy, t)
    page_bytes = 0
    if spec.name in ('mtp', 'dmtp'):
        weights, largest = tensor_bytes(t.snapshot_dir(), t.mtp_prefix)
        if t.family == 'flashnext':
            # The expert tensors (most of the bytes) are stored FP8 and loaded one expert at a time.
            weights, largest = weights // 2, 4 * 2**20
        fixed += weights + 2 * largest + 128 * 2**20
        page_bytes = 2 * t.num_kv_heads * t.head_dim * 2
    elif spec.name == 'dflash2':
        from hibana.proposers.factory import draft_snapshot
        snapshot = draft_snapshot(spec.name, spec.draft_dir, t)  # the checkpoint served: pinned, or --draft DIR
        weights, largest = tensor_bytes(snapshot)
        cfg = json.loads((snapshot / 'config.json').read_text())
        if cfg.get('architectures') == ['LiLiCorrDraftModel']:
            from hibana.model.lilicorr_config import validate_config
            if spec.depth > validate_config(cfg, t):
                raise ValueError('draft depth exceeds the checkpoint trained block size')
            if spec.draft_precision != 'bf16':
                raise ValueError('LiLiCorr uses its published W4A16/BF16 draft weights')
        window = cfg['sliding_window']
        # Active rings (+dummy), one feature window per usable recurrent slot,
        # and two temporaries while gathering and replacing a retained window.
        # Automatic pool sizing passes the most slots its plan gives; explicit
        # pools pass their actual count before allocation. This is a prospective cap.
        fixed += (batch + cache_slots + 2) * window * cfg['hidden_size'] * 2
        from hibana.engine.config import current
        from hibana.proposers.parallel import far_pages
        pages = current()
        row = cfg['num_hidden_layers'] * 2 * cfg['num_key_value_heads'] * cfg['head_dim'] * 2  # a token's draft K/V
        import torch
        if far_pages(pages, cfg, t, torch.cuda.is_available()):  # far pages: the page pool instead of the rings, and the slots' target queries
            from hibana.proposers.draft_pages import PAGE, PagedKV, pool_pages
            picked = -(-((pages.draft_budget or window - 1) - pages.draft_recent) // PAGE)
            fixed += int(pages.draft_pool_gib * 2**30) or pool_pages(batch, window // PAGE + 2, picked) * PAGE * row
            fixed += (PagedKV.head_rows(batch, spec.depth) + PAGE) * row  # the drafted blocks' rows and the unread ones
            fixed += (batch + 1) * pages.draft_queries * t.num_attention_heads * t.head_dim * 2
        else:
            fixed += (batch + 1) * (window + spec.depth + 1) * row
        fixed += weights + 2 * largest + 128 * 2**20 * max(1, -(-batch // 32))  # the draft attention's workspace
    elif spec.name == 'dspark':
        # Inkling's bundled drafter loads with the model: only its head context, workspaces and per-page context K/V
        # come later
        cfg = json.loads((t.snapshot_dir() / 'config.json').read_text())['mtp_config']
        fixed += 256 * 2**20 + cache_slots * cfg['hidden_size'] * 2
        page_bytes = cfg['num_hidden_layers'] * 2 * cfg['num_key_value_heads'] * cfg['head_dim'] * 2
    if spec.name == 'dmtp':
        # on top of the MTP head above: the block drafter's weights; per sliding layer a ring of `window` rows and the
        # block's eight rows for every slot (and a slot 0 that is never used), then eight scratch rows for every padded
        # request of a graph replay; the full-attention layer's K/V per target page and its block and scratch rows; and
        # FlashInfer's split-KV workspace (proposers/dmtp.py, dmtp_graphs.py)
        from hibana.model.dmtp_draft import BLOCK
        from hibana.proposers.factory import draft_snapshot
        snapshot = draft_snapshot(spec.name, spec.draft_dir, t)
        weights, largest = tensor_bytes(snapshot)
        cfg = json.loads((snapshot / 'config.json').read_text())
        layer_row = 2 * cfg['num_key_value_heads'] * cfg['head_dim'] * 2  # one layer's K and V of a token, BF16
        full = len(cfg['dflash_config']['full_attention_layer_ids'])
        sliding = cfg['num_hidden_layers'] - full
        fixed += ((batch + 1) * (cfg['dflash_config']['swa_window_size'] + BLOCK) + batch * BLOCK) * sliding * layer_row
        fixed += (2 * batch + 1) * BLOCK * full * layer_row
        fixed += weights + 2 * largest + 128 * 2**20 * max(1, -(-batch // 32))
        page_bytes += full * layer_row
    # the model's own per-slot state after each verified row (`StatePool.aux`)
    fixed += batch * (spec.depth + 1) * t.slot_state_bytes
    # CUDA graphs, workspaces and cached activation blocks are counted once, by `ledger.after_plan_bytes`.
    return fixed, page_bytes
