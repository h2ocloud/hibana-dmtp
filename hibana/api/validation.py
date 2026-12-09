"""HTTP input normalization and supported output-control validation."""
import math
from hibana.engine.config import REASONING_EFFORTS
from hibana.engine.sampler import InvalidRequest, SamplingParams

# The relaxed rules requests get when they do not set their own (set once by serve()): greedy requests that set
# neither accept_top_k nor accept_margin get ACCEPT_DEFAULT ((1, 0.0): exact; --accept-default), sampled requests that
# do not set accept_soft get ACCEPT_SOFT_DEFAULT (0: exact; --accept-soft), and those that do not set both accept_top_k
# and accept_margin get ACCEPT_SOFT_GATE as theirs ((1, 0.0): no gate, every draft gets e^s; --accept-soft-gate). A
# sampled request's accept_top_k and accept_margin gate its accept_soft (SamplingParams.soft_gate).
ACCEPT_DEFAULT = (1, 0.0)
ACCEPT_SOFT_DEFAULT = 0.0
ACCEPT_SOFT_GATE = (1, 0.0)


def set_accept_default(top_k: int, margin: float, soft: float = 0.0, soft_gate: tuple[int, float] = (1, 0.0)) -> None:
    global ACCEPT_DEFAULT, ACCEPT_SOFT_DEFAULT, ACCEPT_SOFT_GATE
    SamplingParams(accept_top_k=top_k, accept_margin=margin, accept_soft=soft).validate()
    ACCEPT_DEFAULT, ACCEPT_SOFT_DEFAULT, ACCEPT_SOFT_GATE = (top_k, margin), soft, _checked_gate(soft_gate)


def parse_accept_default(text: str | None) -> tuple[int, float]:
    """'off', '' or None -> exact; 'K:M' -> top-k K within M logits."""
    if text is None or text.strip().lower() in ("", "off", "exact", "0", "1", "1:0", "1:0.0"):
        return (1, 0.0)
    try:
        k, m = text.split(":")
        return (int(k), float(m))
    except ValueError as exc:
        raise ValueError("accept default must be K:M, e.g. 2:1.0, or off") from exc


SOFT_GATE_FORM = "the accept_soft gate must be K:M (top K >= 1 within M >= 0 nats of the top token) or off"


def _checked_gate(gate: tuple[int, float]) -> tuple[int, float]:
    try:  # the same range as a request's accept_top_k and accept_margin
        SamplingParams(accept_top_k=gate[0], accept_margin=gate[1]).validate()
    except InvalidRequest as exc:
        raise InvalidRequest(SOFT_GATE_FORM) from exc
    return gate


def parse_soft_gate(text: str | None) -> tuple[int, float]:
    """'off', '' or None -> (1, 0.0): no gate; 'K:M' -> a draft gets e^s only within the target's top K and M nats."""
    if text is None or text.strip().lower() in ("", "off"):
        return (1, 0.0)
    try:
        k, m = text.split(":")
        gate = (int(k), float(m))
    except ValueError as exc:
        raise ValueError(SOFT_GATE_FORM) from exc
    return _checked_gate(gate)


def _sampling_from(body: dict, max_default: int = 512) -> SamplingParams:
    sp = body.get("sampling_params")
    if sp is None:
        sp = {}
    if not isinstance(sp, dict):
        raise InvalidRequest("sampling_params must be an object")
    max_new = next((x for x in (body.get("max_tokens"), body.get("max_completion_tokens"), sp.get("max_new_tokens")) if x is not None), max_default)
    temperature = body.get("temperature", sp.get("temperature", 0.0))
    top_p = body.get("top_p", sp.get("top_p", 0.95))
    top_k = body.get("top_k", sp.get("top_k", 20))
    seed = body.get("seed", sp.get("seed"))
    soft = body.get("accept_soft", sp.get("accept_soft"))
    # JSON has one number type. Accept finite integral floats at the HTTP
    # boundary; the engine contract stays strictly integer (and rejects bool).
    def integer(value):
        return int(value) if type(value) is float and math.isfinite(value) and value.is_integer() else value

    params = SamplingParams(
        max_new_tokens=integer(max_new),
        temperature=temperature if temperature is not None else 0.0,
        top_p=top_p if top_p is not None else 1.0,
        top_k=integer(top_k) if top_k is not None else -1,
        seed=integer(seed),
        ignore_eos=sp.get("ignore_eos", body.get("ignore_eos", False)),
        trace=body.get("trace", sp.get("trace", True)),
        accept_top_k=integer(body.get("accept_top_k", sp.get("accept_top_k", 1))),
        accept_margin=body.get("accept_margin", sp.get("accept_margin", 0.0)),
        accept_soft=soft if soft is not None else ACCEPT_SOFT_DEFAULT,
    )
    given = [k in body or k in sp for k in ("accept_top_k", "accept_margin")]
    if params.greedy and not any(given) and ACCEPT_DEFAULT != (1, 0.0):
        params.accept_top_k, params.accept_margin = ACCEPT_DEFAULT
    elif not params.greedy and not all(given):  # a sampled request's gate is both its fields or the server's
        params.accept_top_k, params.accept_margin = ACCEPT_SOFT_GATE
    params.validate()
    return params


def _stops(body: dict) -> list[str]:
    stop = body.get("stop") or (body.get("sampling_params") or {}).get("stop")
    if stop is None:
        return []
    stops = [stop] if isinstance(stop, str) else stop
    if not isinstance(stops, list) or any(not isinstance(s, str) or not s for s in stops):
        raise InvalidRequest("stop must be a non-empty string or a list of non-empty strings")
    return stops


# Client effort levels onto the template's reasoning_effort (xhigh, medium, low); "none" turns thinking off.
_EFFORT = {"minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh"}


def _template_kwargs(body: dict, default_effort: str = "", thinking: bool | None = None,
                     efforts: dict[str, str] | None = None) -> tuple[dict, bool]:
    """chat_template_kwargs without enable_thinking, and the thinking switch.

    An explicit switch decides first: `thinking` (the Messages API's), else `chat_template_kwargs.enable_thinking`,
    else a top-level `enable_thinking` boolean. A client effort of "off" is read as "none".
    Otherwise the client's effort level (OpenAI `reasoning_effort`, Anthropic `output_config.effort`), else the
    server's `default_effort` (HIBANA_REASONING_EFFORT), does: "none" is thinking off, any other level thinking on at
    that level; neither (or an unknown level) is thinking on at the template's default. The level reaches the
    template only with thinking on, and not over chat_template_kwargs' own reasoning_effort. `efforts` replaces the
    client-to-template mapping for a template with other levels (`Target.template_efforts`); such a template refuses
    a level it does not know and a level beside thinking off, so chat_template_kwargs' reasoning_effort is read the
    same way there: "off" or "none" is thinking off unless a switch says on, a client level becomes the template's,
    and no level is passed with thinking off."""
    kwargs = dict(body.get("chat_template_kwargs") or {})
    config = body.get("output_config")
    effort = body.get("reasoning_effort") or (config.get("effort") if isinstance(config, dict) else None)
    if isinstance(effort, str) and effort.lower() == "off":
        effort = "none"  # llama.cpp-style clients spell thinking off "off"
    effort = effort.lower() if isinstance(effort, str) and effort.lower() in REASONING_EFFORTS else default_effort
    switch = kwargs.pop("enable_thinking", None)
    if switch is None and isinstance(body.get("enable_thinking"), bool):
        switch = body["enable_thinking"]  # top level, as gateways forward an `extra_body` switch
    own = kwargs.get("reasoning_effort")
    if efforts and isinstance(own, str):
        if own.lower() in ("off", "none"):
            del kwargs["reasoning_effort"]
            effort = "none"
        else:
            kwargs["reasoning_effort"] = efforts.get(own.lower(), own)
    thinking = bool(thinking if thinking is not None else switch if switch is not None else effort != "none")
    if efforts and not thinking:
        kwargs.pop("reasoning_effort", None)
    efforts = efforts or _EFFORT
    if thinking and "reasoning_effort" not in kwargs and effort in efforts:
        kwargs["reasoning_effort"] = efforts[effort]
    return kwargs, thinking


def _output_spec(body: dict) -> tuple[str, object] | None:
    """The output constraint a chat request asks for, validated before rendering or admission (engine/grammar.py):
    ("tool_call", function name or None for any tool), ("json_object", None), ("json_schema", schema) or None."""
    spec = None
    choice = body.get("tool_choice")
    if choice is not None and choice not in ("auto", "none"):
        name = (choice.get("function") or {}).get("name") if isinstance(choice, dict) and choice.get("type") == "function" else None
        if choice == "required":
            spec = ("tool_call", None)
        elif isinstance(name, str) and name:
            spec = ("tool_call", name)
        else:
            raise InvalidRequest("tool_choice must be null, 'auto', 'none', 'required' or "
                                 "{'type': 'function', 'function': {'name': ...}}")
        if not body.get("tools"):
            raise InvalidRequest("a tool_choice that requires a call needs tools")
    response_format = body.get("response_format")
    if response_format is not None and response_format != {"type": "text"}:
        kind = response_format.get("type") if isinstance(response_format, dict) else None
        schema = (response_format.get("json_schema") or {}).get("schema") if kind == "json_schema" and isinstance(response_format.get("json_schema"), dict) else None
        if kind == "json_object":
            fmt = ("json_object", None)
        elif isinstance(schema, dict):
            fmt = ("json_schema", schema)
        else:
            raise InvalidRequest('response_format must be {"type": "text"}, {"type": "json_object"} or '
                                 '{"type": "json_schema", "json_schema": {"name": ..., "schema": {...}}}')
        if spec is not None:
            raise InvalidRequest("a tool_choice that requires a call cannot be combined with a JSON response_format")
        spec = fmt
    return spec
