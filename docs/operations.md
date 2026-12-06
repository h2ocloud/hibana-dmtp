# Operate Hibana

`hibana serve bolt` serves the packed Nemotron 3.5 Bolt text model on port 30006 on b12x's GEMMs and fused MoE.
`exact` serves the checkpoint encodings, all nine routed experts and FP32 Mamba state; `fast` and `throughput` add
the calibrated 3-bit copies (a local calibration: `w3-checkpoints/bolt-current` or `HIBANA_W3_CHECKPOINT`), the int8
Mamba state and expert sharing. Every profile serves FP8 KV and SSD caching, and the pinned companion LiLiCorr
checkpoint drafts seven tokens through the parallel DFlash proposer with exact target verification; `--spec 0`
selects ordinary decode. `HIBANA_BOLT_EXPERTS=fp8` selects the grouped native IQ2 routed-expert kernel with FP8
activations. See [Bolt](bolt.md) for formats, measurements, limits and validation.

## Prerequisites

One NVIDIA GB10 (SM 12.1, a DGX Spark; two for [tensor parallel](tensor-parallel.md)), `aarch64`, about 128 GB
unified memory, NVIDIA driver 580 or newer, the CUDA 13 toolkit in `/usr/local/cuda` (DGX OS ships it; FlashInfer
and Hibana compile their GB10 kernels on first use, Hibana's CUDA extensions while the weights load) and
[uv](https://docs.astral.sh/uv/). `--detach` also needs a user systemd session (`loginctl enable-linger` keeps it after
logout).

Five targets, one per process, chosen by name: `27b` (`RadixArk/Qwen3.8-27B-NVFP4` at `319f741`, with the DFlash2
drafter `incoai/Qwen3.8-27B-DFlash2` at `dedf8df`), `flashnext` (`RadixArk/Qwen3.8-Flash-Next-NVFP4` at
`7b71922`, its own MTP head, or the DFlash2 drafter `incoai/Qwen3.8-Flash-Next-DFlash2` at `a22a174` on one Spark),
and on one Spark `nemotron` ([Nemotron 3.5 Super](nemotron.md)), `bolt` ([Nemotron 3.5 Bolt](bolt.md)),
`inkling` ([Inkling 2 Mini](inkling.md)) and `qwen4` ([Qwen4-35B-A3B](qwen4.md)).
`hibana serve` downloads whatever the cache lacks (about 26 GB for the 27B, 135 GB for Flash-Next, 75 GB for Nemotron
Super, 25 GB for Bolt, about 20 GB for Inkling, 47 GB for Qwen4, and in `fast` and `throughput` the calibrated 3-bit
checkpoint: 10, 51 and 49 GB, 9.5 GB for Inkling, none for Bolt and Qwen4) after checking free disk; serving itself runs
offline.

## Install and serve

```bash
uv sync                           # .venv from uv.lock: CUDA 13 PyTorch, FlashInfer, the serving packages, hibana (editable)
uv run hibana serve 27b           # or flashnext; in the foreground, Ctrl-C drains and stops
uv run hibana serve 27b --detach  # or as a user systemd service: hibana status | logs -f | stop
uv run hibana verify              # health, the pinned model, a short exact answer
```

`uv.lock` pins every package; the GB10 group of `pyproject.toml` takes torch from the cu130 index and FlashInfer's JIT
cache from FlashInfer's, constrained to the tested versions in `constraints/`. `uv run` keeps `.venv` in step with
the lock, so after `git pull` the next `uv run hibana serve` uses the new code and packages (a running server keeps
the code it started with).

`hibana serve` resolves the settings (below), checks the host (one GB10, driver, 24 GiB available above the host floor), downloads
missing snapshots, keeps the 3-bit checkpoint on its pinned revision, prints what it will serve, and runs the server
in its own process with the memory guard as a thread: when `MemAvailable` stays under half the host floor for six seconds it
stops the server (SIGTERM, then SIGKILL after 15 s), before unified memory pages the weights. The scheduler already holds
new admissions under that threshold. `--detach` runs the same command as the user systemd service `hibana-qwen38` or
`hibana-flashnext` with the caller's settings and cache paths (`HIBANA_*`, `HF_*`, `CUDA_*`, `TRITON_*`,
`TORCH*`, `XDG_CACHE_HOME`, `TMPDIR` and the like), logging to `$HIBANA_RESULTS/logs/<service>.log` (the previous run's is `.log.1`); `hibana stop`
sends it SIGTERM, so it drains and, with the SSD tier on, stores its cached prefixes. Automatic KV capacity depends
on available memory.

### Upgrading from Sharar

Hibana was called Sharar. What was set up under that name keeps working:

- `sharar` is the same command as `hibana`.
- A `SHARAR_*` setting, in the environment or a config file, is read as its `HIBANA_*` name unless that is set too.
- `~/.local/share/sharar` (results, 3-bit checkpoints, the SSD tier), `~/.config/sharar/sharar.env`, `~/.config/sharar`
  (the opencode and aider files) and `~/.claude-sharar` (Claude Code's login under `hibana launch claude`) are used
  while their `hibana` counterparts do not exist; rename them to switch.
- Detached services are `hibana-<target>` now: stop a running `sharar-<target>` service
  (`systemctl --user stop sharar-qwen38`) before serving from the new checkout.
- The GB10 kernels build once more, under their new names.

## Settings

Every setting is a `HIBANA_*` name. Order, first wins ([hibana/launch/settings.py](../hibana/launch/settings.py)):
the command line (`hibana serve --help`), the environment, the config file (`HIBANA_CONFIG_FILE`, else
`config/gb10.env` in the checkout, else `~/.config/hibana/hibana.env`; [example](../config/gb10.env.example)), the
target's settings (port, service, drafter), the profile's defaults, then the built-in defaults: models in
`HIBANA_HF_CACHE` (default `$HF_HOME`, else `~/.cache/huggingface`; Flash-Next in `HIBANA_FLASHNEXT_CACHE`, default the
same) and results, traces, 3-bit checkpoints, startup caches and logs in `HIBANA_RESULTS` (default
`~/.local/share/hibana`; [the former names](#upgrading-from-sharar) are read too). The startup caches
(`$HIBANA_RESULTS/startup`, [engine/startup_cache.py](../hibana/engine/startup_cache.py)) keep what a start measures the
same way every time, the [verify costs](#adaptive-verification-dflash2), named by everything that changes them (every
file of the `hibana` package, the installed packages, the GPU and driver, the model and draft, the graph shapes and the
settings), so a restart of the same build loads them; delete the directory to measure again (a table timed while something
else used the GPU keeps that noise). The server reads the resolved settings once into `EngineConfig`
([engine/config.py](../hibana/engine/config.py)); `/get_server_info` reports them under `config`.

| Setting | Launcher default | Override |
|---|---|---|
| Target | the one named on `serve` (`27b`, `flashnext`, `nemotron`, `bolt`, `inkling` or `qwen4`) | `HIBANA_TARGET`; Flash-Next reads its model from `HIBANA_FLASHNEXT_CACHE` and takes `HIBANA_FLASHNEXT_TRUNK=fp8\|bf16` (Qwen4 too); Inkling takes `HIBANA_INKLING_TRUNK=bf16\|nf12\|fp8\|w3` (nf12: the BF16 trunk, decode reading its lossless 12-bit copies, the same outputs; w3: the 3-bit checkpoint's attention copies in decode, with `HIBANA_W3_DECODE=1`; [Inkling](inkling.md#3-bit-checkpoint)) |
| Serving profile | `fast` | `hibana serve --exact\|--fast\|--throughput` or `HIBANA_PROFILE` ([below](#serving-profiles)) |
| Proposer / draft proposals | 27B: DFlash2, 15 (16 verify rows); Flash-Next: MTP, 4 (`fast`: up to 8, adaptive, below), or with `HIBANA_PROPOSER=dflash2` (one Spark) DFlash2, 9 (`exact`: 7, `throughput`: 4); Inkling: DFlash2, 7 (`HIBANA_PROPOSER=dspark`: its bundled DSpark, 7, of which 3 are verified) | `HIBANA_PROPOSER`, `HIBANA_SPEC` (0 = plain decode; with adaptive depth, the cap) |
| Draft precision | 27B: FP8; Flash-Next: BF16 (MTP), FP8 (DFlash2) | `HIBANA_DRAFT_PRECISION=bf16` for the 27B publisher's precision |
| Draft checkpoint | the publisher's pinned draft | `hibana serve --draft DIR` or `HIBANA_DRAFT=/dir`: a DFlash2 checkpoint of the same architecture, trained on the served target's features |
| DFlash2 far pages | on for the DFlash2 drafts of the 27B, Flash-Next and Inkling on one Spark; otherwise the draft reads its trained window | `HIBANA_DRAFT_PAGES=0` turns them off; `HIBANA_DRAFT_PAGES=1` requires them (a server that cannot use them refuses to start; with tensor parallelism, where they are not on by default, it turns them on). Unset, they are on where they apply: a sliding-window draft with default RoPE, a target that returns its queries, HIBANA_SSD_DIR not in memory; a page file another server holds turns them off with a warning. Past `HIBANA_DRAFT_BUDGET` context tokens (default: the draft's window less one, 2047) a draft reads the pages of 64 tokens the target attends to most, then its last `HIBANA_DRAFT_RECENT` (512) tokens. After every target forward the target's own queries of the request's last `HIBANA_DRAFT_QUERIES` (8) committed tokens, at the full-attention layer `HIBANA_DRAFT_PICK_LAYER` (default the middle one: layer 35 of the 27B, 27 of Flash-Next, visit 29 of Inkling), are scored against that layer's cached keys, each query over the keys at or before it; a page's score is the attention it receives, summed over heads and queries (and over tensor-parallel ranks). The pages before the recent tokens are taken best first until the next would exceed the budget, and read in input order at the positions right before the recent tokens. The draft's K/V then lives in one pool of 64-token pages instead of a ring a request: a request keeps its newest tokens there, or with a pick its recent tokens and the picked pages, so about as many tokens as its window. The keys are kept without RoPE and the attention rotates each where it reads it, so a page is read in place wherever a pick puts it (the first start compiles that attention kernel, a quarter of a minute). Verification is unchanged, so the output is the target's. The draft's K/V of every 64-token page goes to `draft-pages/` under `HIBANA_SSD_DIR` (one file of at most `HIBANA_DRAFT_SSD_GIB`, 32, and never into the drive's free-space reserve; least recently used first; 20 KiB a token for the pinned drafts), keyed by the tokens up to the page, so a prefix is stored once and a request resumed from the prefix cache finds its history; `HIBANA_DRAFT_POOL_GIB` sizes the pool (it must hold a window of pages for every request of the batch, one pick and 16 pages more; default: a window of pages a request of the batch and room for two picks on their way in: 0.22 GiB at 4 requests, 0.72 GiB at 16 for the pinned drafts, against 0.21 and 0.70 GiB of rings). A picked page that is not in memory is read back in the background while drafts keep their previous pick (the window before a first pick). The pick is first made at the prompt's last prefill forward, and a request admitted onto a cached prefix starts reading the pick of the request that left that prefix at once (it travels with the snapshot, through the SSD tier too), so the first draft usually has its pages. On one Spark the later picks are made during the verification forward (on fixed-width verification graphs; ragged `HIBANA_SPEC_POLICY=budget` rounds pick after the forward): the pick layer signals from inside the forward, the scan runs on a second CUDA stream with the kept queries and the pending token's, and missing pages are read back while the remaining layers run, so the next draft reads the new pick; `HIBANA_DRAFT_PICK_EARLY=0` picks after the forward instead, as tensor-parallel ranks do; `HIBANA_DRAFT_PAGES_WAIT=1` makes a draft wait for its pages (repeatable runs; always with tensor parallelism). The pages outlive the server (a journal beside the file names them, each with a CRC32 that every read checks), so a prefix the SSD tier restores after a restart reads its pages at once, and a prompt prefilled again writes nothing; a draft or target of another revision starts the file empty. Inkling's pages are ranked by the query-key products alone (no relative bias, no sink) |
| Accepted state | reconstruction; Inkling: snapshots (no recurrent state) | `HIBANA_VERIFY_STATE` |
| Context per request (prompt plus output) | 262,144 | `HIBANA_MAX_CONTEXT` / `hibana serve --context-length`. The pool guarantees one request at that length (8 GiB of FP8 KV at 262K; 4.5 GiB as NVFP4) or four at 32K, whichever is more; concurrent requests share the rest and a request that does not fit waits |
| Adaptive verification (DFlash2) | the 27B's `throughput`: on; `exact`, `fast`: off; Flash-Next: none | `HIBANA_SPEC_POLICY=budget\|fixed`: the drafts' calibrated scores and the measured verify costs decide what each round verifies, up to `HIBANA_SPEC` ([below](#adaptive-verification-dflash2)); a `HIBANA_SPEC_DEPTHS` table caps each bucket (no 0 under it); not with `HIBANA_SPEC_STEP_COST` |
| Verify depth per batch size | the proposer's depth at every batch; Flash-Next `fast`: `2:7,4:6` on one Spark, `2:4,4:4` on two, `throughput`: `16:3,32:3,64:3,128:3` (3-bit experts on one Spark), else `16:3`; Flash-Next DFlash2 `fast`: `2:7,4:7`, `throughput`: MTP's | `HIBANA_SPEC_DEPTHS=BUCKET:DEPTH,...` (0 = plain decode; a profile's buckets stay within `HIBANA_SPEC` and `HIBANA_MAX_BATCH`, a limit between buckets verifying what the bucket it pads to does). The 3-bit copies serve calls of at most 128 rows on the 27B and 64 on Flash-Next, so wider verifications run the original weights |
| Adaptive draft depth (MTP and DFlash2) | Flash-Next `fast` with MTP: on, 0.14 (0.2 on two Sparks); DFlash2: off | `HIBANA_SPEC_STEP_COST` (0 = the fixed depth): each request drafts as deep as its own recent acceptance pays for, up to the batch bucket's depth ([MTP](flashnext.md#the-mtp-draft), [DFlash2](flashnext.md#the-dflash2-draft)) |
| Port / service (with `--detach`) | 27B 30001 / `hibana-qwen38`, Flash-Next 30004 / `hibana-flashnext`, Nemotron 30005 / `hibana-nemotron`, Bolt 30006 / `hibana-bolt`, Inkling 30007 / `hibana-inkling`, Qwen4 30008 / `hibana-qwen4` | `hibana serve --port`, `HIBANA_PORT` / `HIBANA_SERVICE` |
| Request traces | off | `hibana serve --traces` (in `$HIBANA_RESULTS/traces`) or `HIBANA_TRACES=/dir` (cap `HIBANA_TRACES_MAX_MIB`, 32768) |
| Calibrated 3-bit checkpoint | `$HIBANA_RESULTS/w3-checkpoints/<target>-current`, kept on the pinned published revision at every serve ([how](w3-calibration.md#where-the-served-copies-come-from)) | `HIBANA_W3_CHECKPOINT=/dir`. Without one the 27B rounds to nearest, the preflight and `/get_server_info` (`w3_warning`) say so ([calibration](w3-calibration.md)); Flash-Next's `fast` and `throughput` refuse to start (fetch the copies, serve `--exact`, or set `HIBANA_W3_DECODE=0` for the FP8 trunk with the NVFP4 experts, about 24% slower), as do Inkling's (or `HIBANA_W3_DECODE=0 HIBANA_INKLING_TRUNK=fp8`, about 28% slower) |
| Flash-Next routed experts | the W3 checkpoint's 3-bit experts when it carries them (`fast`, `throughput`) | `HIBANA_FLASHNEXT_EXPERTS=nvfp4` keeps the checkpoint's NVFP4 experts |
| Flash-Next PLE table on two Sparks | each rank's half of the heads in device memory (23.8 GiB per rank; [tensor parallel](tensor-parallel.md)) | `HIBANA_PLE_RESIDENT=0` reads it from the memory maps on the host, as one Spark does (which prefetches a prompt's later chunks into the page cache) |
| Image input | Nemotron and Bolt: on (their vision encoder, 1.6 GiB); the 27B, Flash-Next and Qwen4: off | `HIBANA_VISION=0` leaves the encoder's memory to the pools; images are then a 400 ([API](api.md#images)). `HIBANA_VISION=1` serves the 27B's, Flash-Next's and Qwen4's vision tower (0.86 GiB, up to 2.2 GiB to encode the largest image); `HIBANA_VISION_MAX_PIXELS` caps their images (default 16,777,216 pixels, 16,384 tokens) |
| Shape-stable prefill numerics | off | `HIBANA_STABLE_NUMERICS=1` (M-invariant kernels for the three row-count-dependent ops; see [limits](#numerical-limits)) |
| Memory left to other programs (host floor) | 6 GiB of `MemAvailable` | `HIBANA_HOST_FLOOR_GIB`: raise it by what other services on the Spark use at their peak; it also moves the admission hold and the memory guard (half of it) and preflight's check (host floor, below) |

For MTP on the 27B, use `HIBANA_PROPOSER=mtp HIBANA_SPEC=3 HIBANA_DRAFT_PRECISION=bf16`. `HIBANA_PROPOSER` is `mtp`,
`dflash2` or, on Inkling, `dspark`.

Further settings, for tuning, diagnostics and the tools (defaults from `engine/config.py`, `launch/` and `tools/`):

| Variable | Default | Meaning |
|---|---|---|
| `HIBANA_HOST` | `127.0.0.1` | The address the server listens on (`hibana serve --host`) |
| `HIBANA_SSD_BLOCK_TOKENS` | 256 | Tokens per SSD-tier KV block; must divide the 2,048-token prefill chunk |
| `HIBANA_SSD_WRITERS` | 4 | The SSD store's writer threads (at least 1) |
| `HIBANA_SSD_STAGING_MIB` | 512 | Backup copies in flight to the SSD writers |
| `HIBANA_SSD_CHUNK_MIB` | 256 | Each half of the SSD restore's staging buffer |
| `HIBANA_SSM_WINDOW` | 16 | With an `int8` or `int4` recurrent state: committed tokens per requantization (8, 16 or 32) |
| `HIBANA_SSM_COMPENSATORS` | 4 (8 for `int4`) | With an `int8` or `int4` recurrent state: FP16 rank-one outlier terms kept beside it (0 to 16) |
| `HIBANA_GDN_PREFILL` | `auto` | GDN prefill kernels: `auto` (CuTe on SM12x where supported), `cute` or `triton` |
| `HIBANA_TRUNK_KEEP_BF16` | unset | A diagnostic: a regex of Flash-Next trunk projections kept in BF16 |
| `HIBANA_DEBUG_SYNC` | off | `1` synchronizes after each phase, so an asynchronous CUDA fault names the phase and batch that launched it |
| `HIBANA_EXIT_ON_FAILURE` | off | `1` ends the process when the engine fails (a CUDA error, say), so a supervisor (Docker's restart policy, systemd's `Restart=`) can start it again; off, the server stays up and `/health` answers 503 until restarted by hand. On two Sparks a failure always ends it |
| `HIBANA_CUDA_ARCH` | `12.1a` | The architecture the CUDA kernels built on first use target |
| `HIBANA_CLAUDE_MODEL` | `claude-hibana-<model>`, e.g. `claude-hibana-nemotron-3.5-super` | The model id `hibana launch claude` gives Claude Code (it accepts only ids containing "claude") |
| `HIBANA_CLAUDE_CONFIG` | `~/.claude-hibana` | Claude Code's configuration directory under `hibana launch claude`, apart from the user's own |
| `HIBANA_EVALS` | unset (the `eval` group) | A sharar-eval checkout for `tools/evaluate.py`, `tools/h2h_pr.py` and `tools/lossy_gate.py` (`--evals`) |
| `HIBANA_EVALS_PYTHON` | unset | That checkout's Python (`--python`; default its `.venv`) |
| `HIBANA_MODEL_ALIAS` | unset | The served model name, as vLLM's `--served-model-name`: `GET /v1/models` lists it as the one entry's `id` (`root` keeps the checkpoint id), and responses report it as `model` |
| `HIBANA_REASONING_EFFORT` | unset | The effort for chat and Messages requests that set neither thinking nor an effort ([API](api.md#chat-controls)): `none` turns thinking off, `minimal` to `max` turn it on at that level; unset, thinking is on at the template's default |
| `HIBANA_MAX_QUEUED` | `0` | Requests queued before HTTP 429; it only raises the profile's limit (16, at least two batches), `0` keeps it |

### Adaptive verification (DFlash2)

DFlash2 drafts its whole block in one forward, then verifies only the drafts worth their time
(`engine/depth.RowBudget`, `HIBANA_SPEC_POLICY=budget`):

- **Scores.** Each draft's probability of acceptance, given the drafts before it were accepted:
  `sigmoid(w . (logit p, gap, j / 15, 1))`, with p the top probability of the lattice row the earlier drafts select,
  gap its top-1 minus top-2 log-probability, and w the pinned draft's calibration (`DRAFT_CALIBRATION` in the target's
  config; `tools/fit_draft_calibration.py` fits one; a `--draft` checkpoint scores the raw probability). A log-odds
  shift per position, learned from the positions the target tested, corrects it while serving. Request i's draft j is
  worth its survival S_ij = q_i1 ... q_ij: acceptance stops at the first rejection.
- **Costs.** After graph capture every verify graph is timed per batch bucket and row total (random tokens, 4K cached
  tokens a row; on two Sparks the slower rank's time), once per build and settings: a restart loads the table from
  the startup cache (35 s of the 27B's `throughput` start); what the graphs do not cover (drafting, acceptance, feedback,
  longer contexts) is a moving mean of each round's GPU time beyond its graph. The table carries the hardware's steps:
  the 27B's 3-bit copies serve calls of at most 128 rows.
- **Rule.** Verify the seats that maximize sum(S) - rate x cost(rows), rate the batch bucket's measured tokens per ms.
  One scored round in 16 verifies every draft, so deep positions keep being tested.
- **Packed verification.** Each request verifies its own number of drafts (`spec_graphs.RaggedVerifyGraphs`, row
  totals per batch bucket): seats go to each request in order of S, so a confident request verifies deep and an unsure
  one shallow. Steady state, the 27B's throughput settings at 10K context: x1.04 at 8 requests and x1.12 at 16 against
  one depth for the batch with the same scores, equal at 1-4. Packed rounds accept on the host:
  `HIBANA_DEVICE_ACCEPT` applies to fixed-depth rounds only. The rows a round verifies follow timed costs, so two
  servers that timed their graphs apart (another Spark, a cleared cache) can verify differently and part at a near tie
  (one greedy h2h reply in 18 did); `exact` keeps the fixed depth so its runs repeat.
- **Sampled batches** verify one depth for every request, chosen before drafting from the drafts' survival per
  position over past rounds, so rejection sampling stays exact; a greedy batch with a constrained request (a grammar)
  verifies every request at the cap.
- **Where it is on.** The 27B's `throughput`, against its fixed 15 (one Spark, greedy / T 0.7): 8 requests x1.14 /
  x1.09, 16 x1.29 / x1.21; two Sparks +9 / +18% greedy (measured before the one-pass relaxed rule); the quick suite
  equal (pooled -0.4 pp, p 0.74). Not `fast`: at 1 and 4 requests it measured x0.96 to x1.05, and it costs a host wait
  every round and eleven packed graphs a batch bucket (`HIBANA_SPEC_POLICY=budget` turns it on). Not Flash-Next
  (`HIBANA_SPEC_POLICY=budget` is refused there): under its expert budget a verify forward reads the same experts
  whatever its rows, so verifying fewer saves nothing, and its depth caps (the experts each verified token keeps) leave
  only moving rows between requests, measured at +1 to +5% greedy and slower under sampling.

`/get_server_info` reports what it learned under `spec_stats.budget`: acceptance per position (greedy and sampled),
the shift, tokens per ms and overhead per bucket, and the row totals (scored rounds) and depths (sampled or
constrained rounds) it verified. MTP keeps its own depth tables and adaptive depth (`HIBANA_SPEC_DEPTHS`, `HIBANA_SPEC_STEP_COST`
above).

### NVFP4 KV

`HIBANA_KV_FORMAT=nvfp4` (`fast` and `throughput` on one Spark, the 27B and Flash-Next; not supported on Nemotron yet) stores K and V as NVFP4: two E2M1 codes
a byte and an E4M3 scale per 16 values, 4.5 bits a value where FP8 takes 8. The same memory holds 16/9 the 27B's tokens
and about 1.4x Flash-Next's (its BF16 index keys keep their size): longer contexts or more requests at once, more
cached prefixes, and fewer bytes read back from the SSD tier.
FlashInfer writes them (`nvfp4_quantize_append_paged_kv_cache_with_slot_mapping`, global scale 1) and its `fa2`
attention reads them; the scales are per-page rows (`KvPool.page_aux`), so the prefix cache and the SSD tier carry them
with each page, and an SSD store keeps its KV format in its identity.

Verification of more than 8 rows a request (the 27B's graphs) runs a GB10 kernel instead,
[kernels/csrc/verify_attn.cu](../hibana/kernels/csrc/verify_attn.cu): one block a request, KV head and chunk of the
context, the codes converted to FP16 once a tile in shared memory, both products on the FP16 tensor cores, the chunks
merged by their log-sum-exps. At 16 rows it takes 2.1-2.2x less time than `fa2` over the same cache at 64-128K with
one to four requests (3x with eight), at `fa2`'s precision or better against exact attention; up to 8 rows `fa2` is
faster and serves. Twelve warps of each block compute, 8 queries each with the products transposed (pages and head
dims as the MMA's rows), while four load and convert the tiles; the splits of the context make whole waves of blocks.
A 27B prefill against a cached prefix of at least 1,024 tokens runs the same tiles without the causal mask, 128
(token, head) rows a block, and merges the chunk's own causal attention (FlashInfer's ragged prefill) into its output:
1.8-2.2x less time than `fa2` and `merge_state` over 8-128K prefixes (a 2,048-token chunk over 128K: 74 against 161 ms
a layer), so the 27B `fast` prefills a 32K prompt in 11.0 s and a 128K one in 74 s.
`HIBANA_VERIFY_ATTENTION=fa2` turns both off.

- **Speed.** Steady-state rounds of the 27B `fast` against `fa2` over NVFP4: 64K 75 against 81.5 ms with one request,
  109 against 139 ms with four (medians, GB10).
- **Accuracy.** Teacher-forced 256 tokens after 32K, 64K and 96K-token prompts against BF16 KV: mean KL 0.0063 where
  FP8 KV's is 0.0039, flat along the generation; argmax agreement 95.7-99.6% (FP8 96.1-99.6%). The lossy gate's
  in-process layers on its short prompts: KL 0.0055 against a floor of 0.0047, tokens a round unchanged.
- **Flash-Next.** Its sparse attention (`kernels/qsa/attention.py`) reads the codes with the hardware's E2M1
  conversion (two codes an instruction), one multiply by the scale and FP16 operands: on a 64K prompt's own page
  selections at or under FP8's time from one row to an 8K prefill chunk. Teacher-forced 256 tokens after 32K, 64K and
  96K-token prompts against BF16 KV: mean KL 0.0084 where FP8's is 0.0059, flat along the generation; argmax agreement
  93.8-98.4% (FP8 96.1-99.6%).
  Steady-state rounds of `fast` within 1% of FP8 or faster (10K and 64K, one and four requests), the first token of a
  64K prompt 18.9 s with either. The lossy gate's in-process layers against FP8 on its 28 prompts: KL 0.0054 against
  a floor of 0.0043, argmax agreement 97.5% (the floor's), tokens a round x0.998 [0.968, 1.027].
- **Screen.** `sim-fp4` (and `sim-k8v4`, `sim-bf16`) keep a BF16 pool and round every write through NVFP4 the way
  FlashInfer's writer does (`kernels/kv_fp4.nvfp4_round`, bitwise its arithmetic), to measure a format without its
  kernels; either target, without the SSD tier.

## Serving profiles

A profile sets the default of every speed/fidelity knob (`profile_defaults` in
[hibana/launch/settings.py](../hibana/launch/settings.py)); a knob set on the command line, in the environment or in
the config file wins. `/get_server_info` reports the profile under `config`.

| Knob | exact | fast (default) | throughput |
|---|---|---|---|
| Relaxed acceptance, greedy requests (`HIBANA_ACCEPT_DEFAULT`) | off | top-3 within 2.0 logits; Flash-Next DFlash2 top-2 within 1.0; Inkling top-2 within 0.5; Bolt off | as fast |
| Relaxed acceptance, sampled requests (`HIBANA_ACCEPT_SOFT`, `accept_soft` in the [API](api.md)) | 0 (exact) | Flash-Next and Nemotron s = 0.5; Inkling 0.25; the 27B and Bolt 0 (exact) | as fast |
| Gate on sampled relaxed acceptance (`HIBANA_ACCEPT_SOFT_GATE`, K:M: e^s only for drafts in the target's top K within M nats of its top token) | off | Inkling 3:2.0; else off (every draft) | as fast |
| Sampled MTP drafts (`HIBANA_MTP_SAMPLE`, [below](#sampled-mtp-drafts)) | off | on where MTP drafts | as fast |
| Calibrated 3-bit decode copies (`HIBANA_W3_DECODE`; on Flash-Next and Nemotron also the routed experts; Bolt's trunk and vocabulary head; Inkling's routed experts, [3-bit checkpoint](inkling.md#3-bit-checkpoint)) | off | on | on |
| Device-resident acceptance (`HIBANA_DEVICE_ACCEPT`) | off | Flash-Next and Nemotron | as fast |
| NVFP4 KV cache (`HIBANA_KV_FORMAT`, [below](#nvfp4-kv)) | FP8 | one Spark: NVFP4 (the 27B and Flash-Next; Nemotron serves FP8 only); two Sparks FP8 | as fast |
| Budgeted expert selection (`HIBANA_MOE_KEEP`, `HIBANA_MOE_BUDGET`) | off | Flash-Next: keep 4, budget 12:64; Nemotron: keep 12, budget 48:128; Bolt: keep 6, budget 20:64; Inkling: keep 4, budget 12:48 | as fast |
| Optimized QSA prefill kernels (`HIBANA_QSA_PREFILL_BACKEND`) | off (original) | Flash-Next: auto (where eligible: SM121, one or two Sparks, through 32K) | as fast |
| Requests decoded together (`HIBANA_MAX_BATCH`) | 4 | 4 | 27B and Inkling 16; Flash-Next 128 (64 with NVFP4 experts) |
| Reduced recurrent state (`HIBANA_SSM_STATE`) | off (FP32) | Nemotron: FP16 with stochastic rounding; Bolt: int8; else FP32 | 8-bit GDN state; Nemotron FP16 with stochastic rounding; Bolt int8 |

Relaxed acceptance for greedy requests accepts a drafted token the target ranks within its top-k and within a logit
margin of its argmax, so outputs are no longer the target's exact greedy continuation; a request can pin exact
acceptance with `accept_top_k: 1` ([API](api.md)). Sampled requests have one rule, s: a drafted token y is also
accepted when u · q(y) < e^s · p(y), so no token comes out more than e^s times as often as the target's law gives
it; `accept_soft: 0` pins exact sampling. `HIBANA_ACCEPT_SOFT_GATE=K:M` (Inkling's `fast` and `throughput` 3:2.0, else off) limits e^s to drafts
the target ranks within its top K and within M nats of its top token; a draft outside takes the exact test, so it
never comes out more often than the target gives it. Sampled with thinking on at 4 requests on one Spark, s = 0.5 decodes
Flash-Next with MTP at 216 tok/s against 183 exact, and the 27B with DFlash2 at 195 against 165. On GPQA-D with thinking
at a 64K cap (Flash-Next, 99 items, paired) s = 0.5 scored 81.8% against 84.8% exact (p 0.51) with answers 18% longer,
so on long reasoning the faster decode buys little: `fast` sets s = 0.5 on Flash-Next and keeps the 27B exact.
Inkling's DSpark drafts are single tokens, which s scales directly ([Inkling](inkling.md#relaxed-verification)).
Accepting outright every draft within a K:M rule (257 and 196) cost long reasoning its accuracy: those tokens came out
at the drafter's probability rather than the target's. The 3-bit copies (3.25 bits per weight, tensor-core kernels for calls of at
most 128 rows on the 27B, 64 on Flash-Next) cover the 27B's MLPs, FP8 projections and FP8 draft (+9.8 GiB resident) and Flash-Next's trunk and FP8 DFlash2 draft; Flash-Next's
3-bit routed experts replace the NVFP4 ones at every row count (17 GiB less resident). The 27B's lm_head keeps its
original format; Flash-Next's has a 3-bit copy, read by calls of at most 64 rows (decode, verify and DFlash2's draft
projection). Speculative decoding itself, the Flash-Next 2-bit draft head, FP8/NVFP4
weights and CUDA graphs are lossless and on in every profile. Benchmarks and gates use `exact`.

Four of the knobs take more than the table shows:

- **`HIBANA_MAX_BATCH`** (`hibana serve --max-batch`, 1-128; graph buckets 1, 2, 4, ... 128). Above four, the pool
  guarantees the batch-four total (4 x 32K tokens) split between the running requests, or one request at the full
  context.
- **`HIBANA_MOE_KEEP=k`, `HIBANA_MOE_BUDGET=[P:]B`** (Flash-Next): a decode or verify forward reads at most B distinct
  experts, or min(B, max(16, P x its requests)): every token's guaranteed top experts, then those with the most router
  probability summed over the forward's tokens. Each token takes up to 10 of them, its guaranteed ones first. The
  guarantee shrinks as the forward grows, 2 x cap / tokens within [2, k], so the cap keeps binding: at 4 and 12:64, up
  to 4 tokens a request keep 4 (one request alone, up to 8), a depth-8 draft of one request or eight requests of 5
  tokens 3, 64 tokens and more 2. The floor of 16 is for a request alone: at 12 its GSM8K fell 4.7 points. Flash-Next's
  DFlash2 depths keep 3 in `fast` ([how](flashnext.md#the-dflash2-draft)).
  `HIBANA_MOE_KEEP` alone gives each token its top k;
  `HIBANA_MOE_KEEP=0` routes in full. A token's experts depend on the rest of its forward, so a greedy reply can change
  with what else the server runs. Nemotron's selection (22 of 512 experts a token) keeps k as each row's floor, lets a
  row's other top-22 experts ride along when the forward reads them anyway, and fills the cap by summed routing weight
  ([how](nemotron.md#serving)). Inkling (8 of 128) selects as Nemotron does: `fast` and `throughput` keep 4 with 12 a request up to 48, with either
  drafter ([numbers](inkling.md#expert-sharing)).
- **`HIBANA_SSM_STATE=fp32|int8|int4|fp16_sr`**: the integer formats quantize each recurrent layer's state per window as
  in LeapQuant ([arXiv 2609.38166](https://arxiv.org/abs/2609.38166); `hibana/cache/ssm_format.py`), a fraction of
  FP32's memory per slot, and need `HIBANA_VERIFY_STATE=reconstruct` (with `snapshots` the state stays FP32). The
  saving pays with many requests (on one Spark the 27B decodes 30% faster at 16) but not at one, where it also
  delays a long prompt's first token, so `fast` keeps FP32. Nemotron's Mamba-2 state also takes `fp16_sr` (stochastic
  rounding keyed on token position and layer): half of FP32's state traffic, and in `fast` with expert sharing; its
  `int8` and `int4` (65 and 53 MiB a slot against FP16's 82) are ungated.
- **`HIBANA_QSA_PREFILL_BACKEND=original|auto|optimized`** (Flash-Next): `auto` runs the optimized SM121 sparse
  eager prefill through 32K where eligible and the original elsewhere; `optimized` requires it. Its score
  arithmetic and tie order differ, so `exact` keeps `original`; it makes 8K and 32K prefill 3-4% faster with
  RULER v2 at 32K unchanged. `HIBANA_STABLE_NUMERICS=1` makes `auto` use the original. The original's eager
  prefill selection runs SM121 kernels with the same pages (`exact`, and `fast` past 32K: 128K prefill -11%,
  [flashnext.md](flashnext.md#sparse-attention-past-2048-tokens)).

A new lossy option enters `fast` (and so `throughput`) only through the lossy-change gate
([CONTRIBUTING](../CONTRIBUTING.md#judge-a-lossy-option)).


### Sampled MTP drafts

With `HIBANA_MTP_SAMPLE=1` a batch with a sampled request does not draft the MTP head's argmax: each step draws its
draft from the request's own law (its temperature, top-k and top-p) over the draft head's 16 best tokens, on
Flash-Next and Nemotron the 2-bit head's shortlist rescored by the target's FP8 rows. The draw is a Philox uniform at the request's draft offset
(engine/sampling_rng.py), so a seeded request stays reproducible; the drafted token feeds the next MTP step. The
verifier gets that law q and its candidates and accepts each draft with probability min(1, p/q), sampling the
residual max(p - q, 0) at the first rejection (engine/rejection.py; on the device with `HIBANA_DEVICE_ACCEPT`): what is
emitted is the target's law p whatever q is, and a token outside the candidates still comes out through the residual.
An argmax draft is accepted with probability p(argmax); a sampled one with sum over tokens of min(p, q). The sampled
rule s tests the draft against the same q (u · q(y) < e^s · p(y)), so its bound holds as with any drafter.

Measured on the SGLang port (Flash-Next QAD 3-bit, MTP depth 4, H100, 40 GPQA-Diamond prompts, T 1.0, top-p 0.95,
top-k 20), tokens a round: argmax drafts 2.55 exact; sampled drafts 3.13 exact (3.15 on the head's top 16, 3.07-3.13 at
draft temperatures 0.8-1.3, so drafts use the request's own); +16-19% tok/s at 4 and 16 requests over argmax exact.
On one Spark (Flash-Next `fast`, sampled with thinking on, 4 requests) sampled drafts decode 183 tok/s exact and 216 at
the profile's s = 0.5. Greedy requests are unchanged (argmax drafts and `HIBANA_ACCEPT_DEFAULT`).

## Request traces

Traces are off unless asked for (`hibana serve --traces`, or `HIBANA_TRACES` naming a directory). Each finished
request is then appended as one JSON line: prompt and output token IDs, sampling parameters, the cached prefix length
and, for speculative requests, every verification round with the accepted count, the draft's proposals, the target's
argmax rows (sampled rows keep only the correction token) and the offsets accepted under the relaxed rule (`rx`).
They measure speculation on real traffic, such as acceptance by draft depth. No text or client metadata is stored.
Files rotate at 64 MiB, and the oldest file is deleted above the cap (32 GiB by default). Writing happens on a
separate thread and never blocks the engine; a full queue or disk counts as `dropped` in `/get_server_info` under
`traces`. Any request can opt out with `"trace": false`; the benchmark and accuracy clients do, so the directory
holds the user's own traffic. `hibana traces --dir DIR` summarizes a directory. The traces are the user's prompts and
stay on this machine unless the user copies them elsewhere.

**Draft confidence (MTP).** With `HIBANA_TRACE_CONFIDENCE=1` beside `HIBANA_TRACES`, each round record also carries
the MTP draft's top-1 probability `p1` and top-1/top-2 margin `m` per drafted position, the calibration data for
adaptive draft depth. It is read when the proposer is built; off, nothing changes.

Inspect `hibana status`, `hibana logs` (detached servers), `/health` and `/get_server_info` for status.
The latter reports draft precision, scheduler settings, KV/state geometry and
cache statistics: locks by owner, snapshots (spare and not), evictions by reason, pruned dead-KV nodes, full
re-prefills, resumes from a branching point, the evictable totals, and the drafters' resume hits and fallbacks
(`cache.draft_resumes`; [cache design](cache_design.md#protection-and-eviction)); `cache.draft_features` reports
retained DFlash2 features.
At 96 slots, the 27B's DFlash2 feature retention reserves up to 1,900 MiB before planning
KV (Flash-Next's, half as wide, half that). The pools take what is available at startup beyond the host floor and the
allocations counted after them ([memory_plan.md](memory_plan.md)). No host-memory tier sits below them: on unified
memory it would hold the same prefixes in the same DRAM.

**SSD tier.** On in every profile (`HIBANA_SSD=0` turns it off), it is the only tier below the GPU pools: an
evicted prefix of 4,096 tokens or more goes to `$HIBANA_RESULTS/ssd/<target>` (`HIBANA_SSD_DIR` moves it, e.g. to
another drive; capacity `HIBANA_SSD_GIB`, default 200, capped at startup to stay out of a reserve of the drive's free
space, or off when that leaves no room) instead of being dropped, and its next request reads it back instead of
prefilling again. At shutdown the server writes every cached prefix there, so stored prefixes survive restarts and
reboots. `cache.ssd` in `/get_server_info` reports usage and restores; `hibana cache` prints the GPU cache and the SSD
tier, or with nothing serving, what the store holds.
Measure it on a real NVMe: a filesystem on a loop device without direct I/O caps reads near 1 GB/s and serves
fresh data from the host page cache. How it works: [cache design](cache_design.md).

While host `MemAvailable` is under half the host floor the scheduler holds new
admissions (`floor_holds` in `/get_server_info`) so running requests can
finish and release memory before the memory guard has to act.

**Host floor.** The MemAvailable Hibana leaves for the OS and other programs (a client, an agent, the page cache):
6 GiB, `HIBANA_HOST_FLOOR_GIB` to change it. The pools get everything else, once Hibana's own allocations after them
are counted: the drafter, the SSD tier's staging, FlashInfer's workspaces, the CUDA graphs, the GPU memory the first
prefill takes outside PyTorch, and the activation blocks PyTorch keeps cached (the server log's "counted after the
pools" line; `/get_server_info`'s `after_plan_gib`). Admission holds, and the memory guard stops the server, only under
half the floor, when other programs have used more than it left them (`HIBANA_HOST_FLOOR_GIB` moves both; main's
`HIBANA_MIN_AVAILABLE_KIB` is retired). Preflight wants the 24 GiB load peak above the floor.
On a Spark shared with other services (a database, a proxy, an image model), raise the floor by what they use at their
peak: at `HIBANA_HOST_FLOOR_GIB=24` the pools leave 24 GiB, admission holds and the guard act under 12 GiB, and
preflight wants 48 GiB available before loading. `/get_server_info` also reports `memory_gib`:
PyTorch's allocated and reserved bytes, now and at their peak, and the process's resident memory. Terms and measurements: [memory_plan.md](memory_plan.md).

## Development

`uv run hibana ...` runs this checkout's code (the editable install); the checks are in
[CONTRIBUTING](../CONTRIBUTING.md#run-checks). Reserve an exclusive GPU window (`flock $HIBANA_RESULTS/.gpu.lock ...`)
before loading a model; `uv run hibana dev --help` lists the in-process diagnostics.

## Numerical limits

The target's arithmetic depends on execution shape even with unchanged weights: prefill features of a fixed
prefix change with the total prefill length and chunking, and greedy continuations can change with batch shape,
verification width or the drafter, because those move the round boundaries a token is computed in. Each
configuration is deterministic run to run. The cause is three kernels whose arithmetic depends on the row count
(cuBLAS's BF16 GEMM for the GDN b/a gates, cuBLASLt's FP8 GEMM for the 5120x6144 output projections at 27 to 32
rows, the gated norm's rows-per-block choice), with FlashInfer's prefill schedule a rare fourth.
`HIBANA_STABLE_NUMERICS=1` swaps in M-invariant replacements for the first three (a prefix is then bit-exact
across prefill lengths, for under 1% prefill cost); chunked and cached-prefix prefills still take different
attention paths. This is why changes are judged on paired quality and speed, not on identical outputs
([evaluation](evaluation.md)).
