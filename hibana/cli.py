"""The `hibana` command: serve a model, talk to it, measure it.

    hibana serve 27b                 # Qwen3.8-27B on 127.0.0.1:30001, in the foreground (Ctrl-C stops it)
    hibana serve flashnext --detach  # Qwen3.8-Flash-Next on :30004 as a background service (hibana stop, hibana logs -f)
    hibana serve nemotron            # Nemotron-3.5-Super (120B-A12B, NVFP4) on :30005, one Spark
    hibana serve bolt                # Nemotron-3.5-Bolt (74B-A9B, packed) on :30006, one Spark
    hibana serve inkling             # Inkling-2-Mini (26B-A3.4B, looped) on :30007, one Spark
    hibana serve qwen4               # Qwen4-35B-A3B on :30008, one Spark
    hibana serve 27b --tp 2          # tensor-parallel on two DGX Sparks
    hibana chat                      # chat with whichever target is serving
    hibana launch claude             # Claude Code (or opencode, aider) set up for the serving target
    hibana status | stop | logs

Settings: command-line flags, then HIBANA_* environment variables, then the config file (HIBANA_CONFIG_FILE, else
config/gb10.env in the checkout, else ~/.config/hibana/hibana.env), then the target's and the profile's defaults
(hibana/launch/settings.py; docs/operations.md).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from hibana.launch.settings import LEGACY_PREFIX, PROFILE_NAMES, TARGET_CHOICES, legacy_names

PROFILE_HELP = {"exact": "the target's own distribution: exact acceptance, no lossy weight copies (benchmarks)",
                "fast": "the default: every measured speed option, lossy ones included (docs/operations.md#serving-profiles)",
                "throughput": "fast with more requests at once (27B 16, Flash-Next 128, Nemotron Super 16; Bolt as fast) for evals and many agents"}


def add_engine_args(p: argparse.ArgumentParser) -> None:
    """`hibana engine`: the server itself, with every setting explicit (what `hibana serve` and the ranks run)."""
    p.add_argument("--target", default=None, help="pinned serving target (default: HIBANA_TARGET, else qwen38)")
    p.add_argument("--host", default=None, help="default: 127.0.0.1")
    p.add_argument("--port", type=int, default=None, help="default: the target's, as `hibana serve` (27B 30001, Flash-Next 30004, Nemotron 30005, Bolt 30006, Inkling 30007)")
    p.add_argument("--proposer", choices=("mtp", "dflash2", "dspark", "dmtp"), default=None, help="default: the target's (27B, Bolt and Inkling dflash2; Flash-Next and Super mtp); dmtp: Qwen4's MTP head plus a block drafter")
    p.add_argument("--verify-state", choices=("snapshots", "reconstruct"), default=None, help="default: the target's (Inkling snapshots, else reconstruct)")
    p.add_argument("--draft-precision", choices=("bf16", "fp8"), default=None, help="parallel draft matrix precision (default: the target's)")
    p.add_argument("--spec", type=int, default=None, help="draft tokens per round (0 = off; default: HIBANA_SPEC, else the proposer's validated depth)")
    p.add_argument("--draft", default=None, help="DFlash2/LiLiCorr checkpoint directory to serve instead of the pinned draft (default: HIBANA_DRAFT)")
    p.add_argument("--traces", default=None, help="directory for opt-in request traces (default: HIBANA_TRACES; unset disables recording)")
    p.add_argument("--traces-max-mib", type=int, default=None, help="prune the oldest trace files above this size (default: HIBANA_TRACES_MAX_MIB or 32768)")
    p.add_argument("--context-length", type=int, default=None, help="largest prompt plus output per request, up to 262144 (default: HIBANA_MAX_CONTEXT, else 262144)")
    p.add_argument("--max-batch", type=int, default=None, help="most requests decoded together, 1-128 (default: HIBANA_MAX_BATCH, else the profile's)")
    p.add_argument("--spec-depths", default=None, help="verify depth per batch bucket as BUCKET:DEPTH pairs, e.g. 8:1,16:0 (0: plain decode; default: HIBANA_SPEC_DEPTHS, else --spec everywhere)")
    p.add_argument("--accept-default", default=None, help="relaxed acceptance for greedy requests without accept_top_k/accept_margin, as K:M "
                   "(default: HIBANA_ACCEPT_DEFAULT, else the profile's); 'off' keeps every request exact")
    p.add_argument("--accept-soft-gate", default=None, help="the gate on --accept-soft for sampled requests without accept_top_k/accept_margin, "
                   "as K:M: only a draft the target ranks within its top K and within M nats of its top token gets e^s "
                   "(default: HIBANA_ACCEPT_SOFT_GATE, else off: every draft)")
    p.add_argument("--accept-soft", type=float, default=None, help="relaxed acceptance for sampled requests without accept_soft, as s: no token comes out more than "
                   "e^s times as often as the target gives it (default: HIBANA_ACCEPT_SOFT, else 0, exact)")
    p.add_argument("--tp", type=int, default=1, help="tensor-parallel ranks, one GPU (Spark) each; rank 0 serves HTTP")
    p.add_argument("--tp-rank", type=int, default=0, help="this process's tensor-parallel rank")
    p.add_argument("--tp-address", default=None, help="HOST:PORT on rank 0's host where the ranks meet (required with --tp > 1)")


def resolved_engine_env(args) -> dict[str, str]:
    """The engine's environment with what `hibana serve` would resolve beneath it, and the flags it would pass filled in.

    `hibana serve` hands the engine every setting (its flags and HIBANA_* environment), so for it nothing changes; run
    by hand, `hibana engine` serves the same target settings and profile (HIBANA_PROFILE, else fast) as `hibana serve`."""
    from hibana.launch import preflight
    from hibana.launch.run import serve_overrides
    from hibana.launch.settings import resolve

    overrides = serve_overrides(args)
    if args.verify_state is not None:
        overrides["HIBANA_VERIFY_STATE"] = args.verify_state
    s = resolve(args.target, overrides=overrides, env=dict(os.environ), tp=args.tp)
    env = {**s.engine_env(preflight.ensure_w3(s, fetch=False)), **os.environ}
    for name, value in (("host", s.host), ("port", s.port), ("proposer", s.proposer),
                        ("verify_state", s.get("HIBANA_VERIFY_STATE", "reconstruct")),
                        ("draft_precision", s.get("HIBANA_DRAFT_PRECISION", "bf16"))):
        if getattr(args, name) is None:
            setattr(args, name, value)
    return env


def run_engine(args, parser) -> int:
    """Serve with explicit settings; whatever is not given resolves as `hibana serve` would (the environment holds the rest)."""
    from hibana import target as targets
    from hibana.distributed import broadcast_pyobj, close_distributed, init_distributed
    from hibana.engine import config as engine_config
    from hibana.proposers.factory import MAX_DEPTHS

    env = None
    if args.tp_rank == 0:  # the other ranks serve with the primary's configuration (broadcast below) and explicit flags
        from hibana.launch.preflight import PreflightError
        try:
            env = resolved_engine_env(args)
        except (ValueError, PreflightError) as exc:
            parser.error(str(exc))
    cfg = engine_config.EngineConfig.from_env(env)
    if args.tp > 1:
        if args.tp_address is None or not 0 <= args.tp_rank < args.tp:
            parser.error("--tp > 1 needs --tp-address and a --tp-rank below --tp")
        if cfg.tp_allreduce not in ("rdma", "nccl"):
            parser.error("HIBANA_TP_ALLREDUCE must be rdma or nccl")
        init_distributed(args.tp_rank, args.tp, args.tp_address, cfg.tp_allreduce)
        cfg = broadcast_pyobj(cfg)  # every rank serves with the primary's environment, not its own
    if args.spec is None:
        env = cfg.spec
        args.spec = int(env) if env not in (None, "", "auto") else {"mtp": 3}.get(args.proposer, MAX_DEPTHS[args.proposer])
    if args.draft_precision == 'fp8' and (not args.spec or args.proposer != 'dflash2'):
        parser.error('--draft-precision fp8 requires an enabled parallel draft')
    traces = args.traces or cfg.traces
    draft_dir = args.draft or cfg.draft_dir
    if draft_dir and (not args.spec or args.proposer not in ('dflash2', 'dmtp')):
        parser.error('--draft requires an enabled parallel draft')
    max_mib = args.traces_max_mib if args.traces_max_mib is not None else cfg.traces_max_mib
    if max_mib < 1:
        parser.error("--traces-max-mib must be a positive integer")
    from hibana.api.validation import parse_accept_default, parse_soft_gate
    try:
        accept_default = parse_accept_default(args.accept_default if args.accept_default is not None else cfg.accept_default)
        soft_gate = parse_soft_gate(args.accept_soft_gate if args.accept_soft_gate is not None else cfg.accept_soft_gate)
    except ValueError as exc:
        parser.error(str(exc))
    accept_soft = args.accept_soft if args.accept_soft is not None else cfg.accept_soft
    if not math.isfinite(accept_soft) or accept_soft < 0:
        parser.error("--accept-soft must be a finite number >= 0")
    if not args.spec:
        accept_default, accept_soft, soft_gate = (1, 0.0), 0.0, (1, 0.0)  # no speculation, nothing to relax
    max_context = args.context_length if args.context_length is not None else cfg.max_context
    from hibana.engine.profile import MAX_CONTEXT
    if max_context is not None and not 2 <= max_context <= MAX_CONTEXT:
        parser.error(f"--context-length must be in [2, {MAX_CONTEXT}]")
    max_batch = args.max_batch if args.max_batch is not None else cfg.max_batch
    from hibana.engine.profile import MAX_BATCH
    if not 1 <= max_batch <= MAX_BATCH:
        parser.error(f"--max-batch must be in [1, {MAX_BATCH}]")
    spec_depths = args.spec_depths if args.spec_depths is not None else cfg.spec_depths
    target = args.target or cfg.target
    if target == "bolt" and args.spec and (args.proposer != "dflash2" or not 1 <= args.spec <= 7):
        parser.error("Bolt has no in-checkpoint MTP; use LiLiCorr DFlash2 at depth 1..7, or --spec 0")
    if args.tp > 1:
        family = targets.get(target).family
        if family not in ("qwen38", "flashnext"):
            parser.error("tensor parallel serves the 27B and Flash-Next")
        if family == "qwen38" and args.spec and args.proposer == "mtp":
            parser.error("the 27B serves tensor-parallel with DFlash2, not MTP")
        if family == "flashnext" and args.spec and args.proposer in ("dflash2", "dmtp"):
            parser.error("Flash-Next serves DFlash2 and DMTP on one Spark: serve MTP tensor-parallel")
    # One configuration for the process: the environment with the command line applied.
    engine_config.install(cfg.replace(spec=str(args.spec), proposer=args.proposer, traces=traces, traces_max_mib=max_mib, draft_dir=draft_dir,
                                      target=target, max_context=max_context, accept_default=f"{accept_default[0]}:{accept_default[1]}",
                                      max_batch=max_batch, spec_depths=spec_depths if args.spec else None,
                                      accept_soft=accept_soft, accept_soft_gate=f"{soft_gate[0]}:{soft_gate[1]}"))
    from hibana.api.server import serve
    serve(args.host, args.port, spec=args.spec, proposer=args.proposer, state_strategy=args.verify_state,
          draft_precision=args.draft_precision, traces=traces, traces_max_mib=max_mib, draft_dir=draft_dir,
          accept_default=accept_default, target=target,
          max_context=max_context, max_batch=max_batch, accept_soft=accept_soft, accept_soft_gate=soft_gate)
    if args.tp > 1:
        close_distributed()
    return 0


def engine_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hibana engine", description=add_engine_args.__doc__)
    add_engine_args(p)
    return p


def add_target(p: argparse.ArgumentParser, help: str = "27b, flashnext, nemotron (Super), bolt (Nemotron Bolt), inkling (Inkling-2-Mini) or qwen4 (Qwen4-35B-A3B)") -> None:
    p.add_argument("target", nargs="?", choices=TARGET_CHOICES, metavar="TARGET", help=help)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hibana", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("serve", help="serve a model (in the foreground; --detach for a background service)")
    add_target(p, "27b, flashnext, nemotron (Super), bolt (Nemotron Bolt), inkling (Inkling-2-Mini) or qwen4 (Qwen4-35B-A3B); default: HIBANA_TARGET")
    g = p.add_mutually_exclusive_group()
    for name in PROFILE_NAMES:
        g.add_argument(f"--{name}", dest="profile", action="store_const", const=name, help=PROFILE_HELP[name])
    p.add_argument("-d", "--detach", action="store_true", help="run as a user systemd service (hibana stop | status | logs)")
    p.add_argument("--tp", type=int, choices=(1, 2), default=1, help="2: tensor-parallel on two DGX Sparks (docs/tensor-parallel.md)")
    p.add_argument("--port", type=int, default=None, help="default: 30001 for the 27B, 30004 for Flash-Next, 30005 for Nemotron Super, 30006 for Bolt, 30007 for Inkling")
    p.add_argument("--host", default=None, help="default: 127.0.0.1")
    p.add_argument("--context-length", type=int, default=None, help="largest prompt plus output per request (default 262144)")
    p.add_argument("--max-batch", type=int, default=None, help="most requests decoded together, 1-128 (default: the profile's)")
    p.add_argument("--traces", action="store_true", help="record each request's token IDs and speculative rounds (HIBANA_TRACES, else $HIBANA_RESULTS/traces)")
    p.add_argument("--draft", default=None, help="serve this DFlash2/LiLiCorr checkpoint directory instead of the publisher's draft")
    p.add_argument("--proposer", choices=("mtp", "dflash2", "dspark", "dmtp"), default=None, help=argparse.SUPPRESS)
    p.add_argument("--spec", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--draft-precision", choices=("bf16", "fp8"), default=None, help=argparse.SUPPRESS)
    p.add_argument("--spec-depths", default=None, help=argparse.SUPPRESS)
    p.add_argument("--accept-default", default=None, help=argparse.SUPPRESS)
    p.add_argument("--service", default=None, help=argparse.SUPPRESS)  # the systemd unit name (tools that serve their own arm)
    p.add_argument("--no-fetch", action="store_true", help=argparse.SUPPRESS)  # the detached child: the parent fetched

    sub.add_parser("stop", help="stop a detached server").add_argument("target", nargs="?", choices=TARGET_CHOICES, metavar="TARGET")
    sub.add_parser("status", help="what is serving, with which settings").add_argument("target", nargs="?", choices=TARGET_CHOICES, metavar="TARGET")
    sub.add_parser("cache", help="what is cached: the GPU prefix cache and the SSD tier").add_argument("target", nargs="?", choices=TARGET_CHOICES, metavar="TARGET")
    p = sub.add_parser("logs", help="the log of a detached server")
    add_target(p)
    p.add_argument("-n", "--lines", type=int, default=50)
    p.add_argument("-f", "--follow", action="store_true")

    p = sub.add_parser("chat", help="chat with the serving model in the terminal")
    add_target(p, "default: whichever target is serving")
    p.add_argument("--think", action="store_true", help="enable the model's thinking mode")
    p.add_argument("--show-thinking", action="store_true", help="print thinking content as it streams")
    p.add_argument("--system", default=None)
    p.add_argument("--max-tokens", type=int, default=8192, help="reply budget, thinking included")
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    p.add_argument("--no-trace", action="store_true", help="do not record this conversation")
    p.add_argument("--timeout", type=float, default=600)

    from hibana.launch.ctl import HARNESSES
    p = sub.add_parser("launch", help="start a coding agent (claude, opencode or aider) set up for the serving model; `show` prints the settings for others")
    p.add_argument("harness", choices=HARNESSES)
    p.add_argument("--target", choices=TARGET_CHOICES, default=None, help="before the agent name; default: the target that is serving")
    p.add_argument("args", nargs=argparse.REMAINDER, help="passed to the agent unchanged")

    p = sub.add_parser("traces", help="summarize the recorded traces")
    p.add_argument("--dir", default=None, help="default: HIBANA_TRACES, else $HIBANA_RESULTS/traces")
    p = sub.add_parser("verify", help="check a running server: health, pinned model, a short answer")
    add_target(p, "default: whichever target is serving")
    p.add_argument("--url", default=None)

    dev = sub.add_parser("dev", help="engine diagnostics (in-process: they load the model themselves)")
    dsub = dev.add_subparsers(dest="dev_command", required=True, metavar="TOOL")
    p = dsub.add_parser("check", help="validate host, GPU and pinned snapshot")
    p.add_argument("--no-gpu", action="store_true")
    dsub.add_parser("describe", help="print the pinned target facts")
    p = dsub.add_parser("prompts", help="write the fixed prompt set as token IDs (for generate and profile)")
    p.add_argument("--out", required=True)
    p = dsub.add_parser("generate", help="greedy/sampled generation for one fixed prompt (eager decode)")
    p.add_argument("--prompts", required=True, help="prompts.json from `hibana dev prompts`")
    p.add_argument("--name", required=True)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    p = dsub.add_parser("repl", help="chat with an in-process engine (no server), with speed stats")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--system", default=None)
    p.add_argument("--prompt", default=None, help="one-shot: answer this and exit")
    p.add_argument("--no-graphs", action="store_true")
    p.add_argument("--spec", type=int, default=0, help="MTP speculative decoding with k draft tokens")
    p = dsub.add_parser("profile", help="kernel time breakdown for prefill or decode")
    p.add_argument("--prompts", required=True)
    p.add_argument("--name", default="rand2048")
    p.add_argument("--mode", choices=["prefill", "decode", "both"], default="both")
    p.add_argument("--top", type=int, default=30)
    for name, module in (("tp-comm", "profiling.tp_comm"), ("tp-draft-head", "profiling.tp_draft_head")):
        p = dsub.add_parser(name, help=f"two Sparks: {module} on both ranks")
        p.add_argument("args", nargs=argparse.REMAINDER)
        p.set_defaults(module=module)

    add_engine_args(sub.add_parser("engine"))  # hidden below: what serve and the ranks run
    sub._choices_actions = [a for a in sub._choices_actions if a.dest != "engine"]  # not listed in --help
    return parser


def main(argv: list[str] | None = None) -> int:
    if any(k.startswith(LEGACY_PREFIX) for k in os.environ):
        # the settings' former names: read as HIBANA_*, here and in every process this one starts
        os.environ.update(legacy_names(os.environ))
    parser = build_parser()
    args = parser.parse_args(argv)
    from hibana.launch import ctl, lxcfs, run

    if args.command in ("engine", "dev") or (args.command == "serve" and args.tp == 1):
        # Before anything imports torch. On two Sparks only the ranks (`hibana engine`) restart in the namespace: in it
        # the process is root, and the launcher's ssh would read root's keys instead of the user's.
        lxcfs.reexec_if_needed()
    if args.command == "serve":
        return run.serve(args)
    if args.command == "engine":
        return run_engine(args, parser)
    if args.command == "stop":
        return run.stop(args)
    if args.command == "status":
        return run.status(args)
    if args.command == "cache":
        return run.cache(args)
    if args.command == "logs":
        return run.logs(args)
    if args.command in ("chat", "launch", "verify"):
        s = run.serving(args.target)
        if s is None:
            sys.exit(f"nothing is serving: {run.SERVE_HINT} first")
        if args.command == "chat":
            return ctl.cmd_chat(args, s)
        if args.command == "launch":
            return ctl.cmd_launch(args, s)
        return ctl.verify(args.url or s.url, s)
    if args.command == "traces":
        from hibana.engine.traces import summarize
        directory = args.dir or run.resolve("27b", traces=True).traces
        if not directory or not Path(directory).is_dir():
            sys.exit(f"no traces at {directory} (serve with --traces, or give --dir)")
        print(json.dumps(summarize(str(directory)), indent=2))
        return 0
    return dev(args, parser)


def dev(args, parser) -> int:
    from hibana import config

    if args.dev_command == "check":
        try:
            report = config.check(require_gpu=not args.no_gpu)
        except Exception as exc:  # noqa: BLE001 - report every failure plainly
            print(f"hibana check FAILED: {exc}", file=sys.stderr)
            return 1
        print("hibana check OK")
        for k, v in report.items():
            print(f"  {k}: {v}")
        return 0
    if args.dev_command == "describe":
        facts = {k: v for k, v in vars(config).items() if k.isupper()}
        print(json.dumps(facts, indent=2, default=str))
        return 0
    if args.dev_command == "prompts":
        from pathlib import Path

        from hibana.engine.prompts import write_prompts

        for name, ids in write_prompts(Path(args.out)).items():
            print(f"  {name}: {len(ids)} tokens")
        return 0
    if args.dev_command == "generate":
        from hibana.engine.run import generate_cli

        return generate_cli(args.prompts, args.name, args.max_new_tokens, args.temperature)
    if args.dev_command == "repl":
        from hibana.engine.chat import chat_cli

        return chat_cli(args.max_new_tokens, args.temperature, args.thinking, args.system, args.prompt, args.no_graphs, args.spec)
    if args.dev_command == "profile":
        from hibana.engine.run import profile_cli

        return profile_cli(args.prompts, args.name, args.mode, top=args.top)
    if args.dev_command in ("tp-comm", "tp-draft-head"):
        from hibana.launch import tp
        from hibana.launch.settings import resolve

        return tp.diagnostic(args.module, args.args, resolve("27b"))
    return 2
