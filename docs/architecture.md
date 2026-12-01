# Engine architecture

One GB10 (or two, tensor-parallel), five pinned targets (Qwen3.8-27B, Qwen3.8-Flash-Next and, on one Spark,
Nemotron-3.5-Super, Bolt and Inkling-2-Mini), one target per process. The contracts between the parts are in [interfaces](interfaces.md).

## Layout

```
api/        HTTP: OpenAI chat, Anthropic Messages, /generate; chat templates, detokenizer, validation,
            tool-call and reasoning parsers, the refusal guard
engine/     loop (engine thread, request tickets) and scheduler (admission, chunked prefill, decode batches)
            executor (pools, prefill/decode steps, attention plans, graphs, warmup, SSD tier setup)
            spec (draft -> verify -> accept), accept/rejection (acceptance rules), depth (draft depth per batch)
            graphs, spec_graphs, accept_graphs, graph_set (CUDA graphs); grammar (constrained output)
            config (EngineConfig), contracts, traces
cache/      KV pool and sliding-window pool, state pool, radix prefix cache (GPU and SSD), request state, SSD tier and store, ledger,
            speculation memory budget
model/      Qwen38 (the 27B) and its layers; flashnext/, nemotron/ (Super), bolt/ and inkling/; mtp.py (27B MTP head);
            parallel_draft.py (DFlash2 body); lilicorr.py (Bolt's LiLiCorr draft); draft_linear.py
proposers/  factory; DFlash2 (parallel*), MTP (mtp*), Inkling's DSpark (dspark); draft heads (draft_head, draft_vocab)
kernels/    dispatch (ops.py), attention planner, 3-bit GEMM and MoE, FP8 GEMV, fused Triton kernels, the RDMA
            one-shot all-reduce, vendored fla and qsa kernels
weights/    safetensors loading, ModelOpt NVFP4/FP8 linears, the Linear interface, tensor-parallel sharding,
            3-bit calibration and checkpoints
distributed.py  tensor-parallel rank group and collectives
cli.py      the `hibana` command (serve, chat, launch, status, ...; `engine` is the server with explicit settings)
launch/     what `hibana serve` does before the engine: settings and profiles, preflight and downloads, the memory
            guard, --detach services, two Sparks (tp.py), the client commands
target.py   Target value per checkpoint (geometry, optional family fields), registry, loader
config.py   the 27B's constants and paths for kernels, tools and tests; check(), the preflight
hardware/   GB10 facts (compute capability, driver floor, memory budget)
tokenizer.py  the pinned snapshot's tokenizer (`tokenizers`, no transformers)
benchmark_workloads.py  the fixed benchmark prompts (code, design, reasoning) the profilers read
```

## What holds it together

- **Ownership.** `StateManager` alone moves pages, slots and the committed prefix; the scheduler never touches
  tensors; proposers own their draft state ([interfaces](interfaces.md)).
- **Memory.** The ledger sizes the pools from the `Target`. The radix cache and the SSD tier
  are model-agnostic and carry Flash-Next's extra state through `StatePool.register_aux` and
  `KvPool.register_page_aux`.
- **One speculative round.** `SpecDecoder` drives every proposer: reserve, propose, verify (graph or eager),
  accept (exact, relaxed or sampled rejection), commit, feed back.
- **Configuration.** Every `HIBANA_*` setting is a field of one `EngineConfig` (`engine/config.py`), built at
  startup and reported by `/get_server_info`. The serving profiles (`hibana/launch/settings.py`) set
  the defaults ([operations](operations.md#serving-profiles)).
- **Model contract.** A model exposes `forward`, `logits`, `linears()`, `register_pages`, `register_state` and
  `forward_extras()`; side inputs (Flash-Next's PLE rows and sparse-attention bookkeeping) travel on
  `ForwardContext.extras`, so `engine/` holds no model-specific code. Image input is the one exception, as a request
  input every vision target shares: a model with it has `vision`, the `VisionEncoder` contract (`engine/contracts.py`:
  its image tokens, placeholder count, preprocessing and `encode`), the only part of it `engine/` reads; a request's
  images ride on `Request.media` and reach prefill as `ForwardContext.media_rows` / `media_embeds` (`engine/media.py`).
- **Speculator parts.** A proposer declares its `Capabilities` (sampled, depth, graphs, device acceptance,
  checkpoint cache, stored payload, ...); the engine reads the flags instead of probing methods. Draft heads
  (`proposers/draft_head.py`) and the depth policy (`engine/depth.py`) are shared.
- **Kernels.** One `Linear` interface over every weight format (`weights/linear.py`), one `AttentionPlanner`
  per KV geometry (`kernels/attention_plan.py`), one graph-set helper (`engine/graph_set.py`).
- **Tensor parallel.** Every rank runs the whole engine; rank 0 serves HTTP and broadcasts each scheduler
  command, so ranks step in lockstep ([tensor parallel](tensor-parallel.md)).

## Capability matrix

| Capability | 27B | Flash-Next | Nemotron ([details](nemotron.md)) | Bolt ([details](bolt.md)) |
|---|---|---|---|---|
| Served drafter | DFlash2, k=15 | MTP, k=4 (in `fast` up to 8, chosen per request), 2-bit draft head | its MTP head, k=3 (`fast` 5 for one request, 4 for two to four), 2-bit draft head | LiLiCorr DFlash2, k=7 (`--spec` 1 to 7) |
| Other drafters | MTP (BF16, unfused) | DFlash2, k=9 (`exact` 7, `throughput` 4), FP8, on one Spark (`HIBANA_PROPOSER=dflash2`) | none | none (no MTP head) |
| CUDA graphs: decode, verify, draft | yes | yes, dense and sparse-selecting variants | yes | yes |
| Device-resident acceptance | opt-in | on in `fast` and `throughput` | on in `fast` and `throughput` | opt-in |
| Exact / relaxed / sampled acceptance | yes | yes | yes | yes (exact in every profile) |
| Constrained output (JSON schema, forced tool calls) | yes | yes | yes | yes |
| Calibrated 3-bit weights | layers and draft (decode copies) | trunk (decode copies) and routed experts (the only copy) | trunk (decode copies) and routed experts (the only copy) | trunk and vocabulary head (decode copies), from a local calibration |
| Weight formats | NVFP4 MLPs, FP8 projections | FP8 trunk; 3-bit routed experts (NVFP4 in `exact`; split by expert on two Sparks) | the checkpoint's: NVFP4 experts (3-bit in `fast` and `throughput`), FP8 Mamba/attention/head projections, BF16 router and latent projections | the checkpoint's: IQ2_XXS experts, Q8_0 attention, latent and head projections, NVFP4 Mamba projections, BF16 router |
| Prefix cache, SSD tier, 262K context | yes | yes (sparse attention past 2,048 tokens) | yes (Mamba-2 state as the GDN's) | yes (Mamba-2 state as Super's) |
| Tensor parallel on two Sparks | yes | yes | no | no |
| Image input ([API](api.md#images)) | no | no | yes | yes |

Inkling-2-Mini is outside the matrix: incoai's DFlash2 draft (all 7 verified) or its bundled DSpark drafter (a block of
7, the first 3 verified), decode and verify graphs, exact arithmetic in `exact` and an FP8 trunk, expert sharing,
relaxed greedy acceptance (top 2 within 0.5) and gated soft sampled acceptance in `fast` and `throughput`, the prefix
cache with the SSD tier, text only, one Spark
([details](inkling.md)).

## Repository boundaries

| Code | Where | Why |
|---|---|---|
| Engine, models, kernels, weights, cache, proposers | `hibana/` | Proposers share the verify graphs, state ownership, kernels and draft heads with the target. |
| HTTP evals and speed benchmarks | [sharar-eval](https://github.com/sharar-project/sharar-eval) | They import nothing from `hibana` and run against any server. |
| In-process profilers and the lossy gate's in-process layers | `profiling/`, `tools/gate/` | They reach into engine internals and version with them. |
| Target-model and drafter training (distillation, LoRA, drafter adaptation) | a separate repository when it starts | Its own dependencies; uses Hibana as the rollout server and `--draft DIR` to serve a drafter. Drafter training on recorded traffic left this repository at the tag `archive/draft-training`. |

## Performance rules

- Abstractions resolve at construction and capture time, never per call: a `Linear` picks its kernel per
  captured row count once, capabilities are read when the speculator is installed, model side inputs fill
  static buffers the graphs own. Inside a CUDA graph the Python layer costs nothing; host work between replays
  is what matters.
- Host time per round is a metric: report GPU idle gaps (`profiling/flashnext_round.py --gap-profile` on
  Flash-Next, the engine-loop round on the 27B) for changes to the round, and do not increase them.

## Non-goals

Serving more than one target in one process, a general model zoo or plugin registry, and hardware other than the GB10.
