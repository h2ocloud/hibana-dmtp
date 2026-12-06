# HTTP API

The launcher exposes the API at `http://127.0.0.1:30001`; `hibana chat` is a terminal client for it. The supported target
context is 262,144 tokens as launched (`HIBANA_MAX_CONTEXT`). At most the profile's batch size runs at once
(`HIBANA_MAX_BATCH`: 4 in `fast` and `exact`; in `throughput` 16 on the 27B and 128 on Flash-Next, 64 with NVFP4
experts), and at least two batches (and at least 16 requests) can queue. Admission also checks the output budget and
speculative scratch capacity.

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat, optional reasoning and parsed tool calls |
| `POST /v1/messages` | Anthropic Messages on the chat path: thinking, text and tool_use blocks |
| `POST /v1/messages/count_tokens` | Rendered prompt length of a Messages request |
| `POST /v1/completions` | Text completions |
| `POST /generate` | Native text or token-ID input, output IDs and request metadata |
| `POST /v1/tokenize` | Token counting/encoding |
| `POST /flush_cache` | Invalidate reusable prefixes; locked prefixes drain safely |
| `GET /v1/models` | Supported model, including the served `max_model_len` (the id is `HIBANA_MODEL_ALIAS` when set; `root` stays the checkpoint id) |
| `GET /health` | Engine availability |
| `GET /get_server_info` | Serving profile, scheduler, cache and speculation statistics |
| `GET /metrics` | Metrics |

When `HIBANA_MODEL_ALIAS` is set, chat and text completion responses report the alias in `model`, including streaming chunks and usage chunks, and `/v1/messages` uses it when the request omits `model`. Otherwise, they report the served checkpoint id.

## Chat controls

| Field | Supported behavior |
|---|---|
| `messages` | Nonempty conversation rendered with the pinned snapshot template; `image_url` parts on a target serving images ([images](#images)). Earlier assistant turns' `reasoning_content` is rendered on every target (Nemotron's template variable `truncate_history_thinking` defaults to false here; `chat_template_kwargs` can set it), so a new user turn appends to the cached prompt instead of changing it |
| `stream` | Server-sent events ending with `[DONE]` |
| `max_tokens` / `max_completion_tokens` | Requested output budget |
| `temperature`, `top_p`, `top_k`, `seed` | Validated sampling parameters. An omitted `temperature` is OpenAI's 1.0 (with Hibana's defaults top_p 0.95 and top_k 20, kept because the fused sampled verify needs a top_k; not every model's generation config sets them); send `temperature: 0` for greedy. OpenCode sends no sampling fields, and greedy thinking looped until `max_tokens` in its runs. `/v1/completions` and `/generate` keep greedy as their default |
| `stop` | A nonempty string or list of nonempty stop strings |
| `n` | 1 to 16 choices (non-streaming). The prompt is prefilled once by a one-token primer and published to the prefix cache; the n samples resume at its last chunk end (at most 64 tokens re-prefilled each) and decode side by side, up to the batch size at a time. With a `seed`, choice i uses seed + i; use a temperature above 0 for distinct choices |
| `chat_template_kwargs.enable_thinking` | True or false sets thinking on or off, over any effort level. Omitted, the effort decides (below), and with no effort thinking is on |
| `reasoning_effort` | `none` turns thinking off. `minimal`, `low`, `medium`, `high` turn it on and select the template's reasoning instruction (`low`, `low`, `medium`, `xhigh`; `xhigh` and `max` map to `xhigh`, the default). Omitted or unknown, the server's `HIBANA_REASONING_EFFORT` applies the same way, and with neither, thinking is on at the template's default; `chat_template_kwargs.reasoning_effort` takes precedence. Nemotron's templates have only `medium_effort` (`{reasoning effort: efficient}`): `low` and `medium` set it, `high` keeps full reasoning, and `chat_template_kwargs.medium_effort` takes precedence |
| `tools` | Tool schemas passed to the template; generated calls are parsed |
| `tool_choice` omitted/null/`auto` | Unconstrained model choice |
| `tool_choice: "none"` | Omit tool schemas from the prompt and tool-call parsing |
| `tool_choice: "required"` / `{"type":"function","function":{"name":...}}` | Constrained: one or more calls to any tool / exactly one call to that tool ([constrained output](#constrained-output)) |
| `response_format` omitted/null/`{"type":"text"}` | Ordinary text output |
| `response_format: {"type":"json_object"}` / `{"type":"json_schema","json_schema":{"schema":{...}}}` | Constrained: a JSON object / JSON valid against the schema ([constrained output](#constrained-output)) |
| `trace` | `false` excludes this request from the opt-in [trace sink](operations.md#request-traces); accepted on every generation route |
| `accept_top_k`, `accept_margin` | Relaxed speculative acceptance for greedy requests: a drafted token is also accepted when the target ranks it within its top `accept_top_k` and within `accept_margin` logits of the argmax (a log-probability ratio; 1.0 means at least 37% of the top probability). Faster, and no longer the target's exact continuation; the per-request `spec_relaxed_tokens` counts such tokens. **A greedy request that sets neither field gets the server's default**, which the serving profile chooses ([operations](operations.md#serving-profiles); `fast`: top-3 within 2.0, Flash-Next with DFlash2 top-2 within 1.0, Inkling top-2 within 0.5, Bolt off; `exact`: off). Send `accept_top_k: 1` for the exact continuation on one request. On a sampled request with `accept_soft` the two fields are its gate instead: only a draft the request's law ranks within its top `accept_top_k` and within `accept_margin` nats of its top token gets e^s. A sampled request that sets both gets that gate (`1` and `0`: none); one that does not set both gets the server's `--accept-soft-gate` (none unless the server sets one; Inkling's `fast`: 3:2.0), whatever single field it sends. Accepted on every generation route |
| `accept_soft` | Relaxed speculative acceptance for sampled requests, s ≥ 0: a drafted token y (MTP, DFlash2 or DSpark) keeps its acceptance draw u and is also accepted when u · q(y) < e^s · p(y), q the draft's law and p the request's. No token then comes out more than e^s times as often as the target's law gives it (KL to the target ≤ s); `0` is exact sampling. Unset: the server's `--accept-soft` (`HIBANA_ACCEPT_SOFT`; `fast` 0.5 on Flash-Next and Nemotron, 0.25 on Inkling, gated 3:2.0; 0 elsewhere). With a gate (`accept_top_k` and `accept_margin` above, or the server's `--accept-soft-gate`, `HIBANA_ACCEPT_SOFT_GATE`) a draft outside it takes the exact test, so it never comes out more often than the target gives it. Greedy requests ignore it |

`GET /get_server_info` reports `speculative.draft` (the served draft
directory), `speculative.accept_default` (with `accept_soft_gate`: null, or the server's gate as `accept_top_k` and
`accept_margin`), `spec_stats` (rounds, proposed, accepted, emitted, `relaxed_accepts`) and, when
tracing is on, `scheduler.traces` (records, bytes, `dropped`).

`none` does not install a token constraint;
it suppresses supplied tool schemas and returns ordinary generated content.
Hibana does not execute tools. Clients perform calls and submit subsequent turns.

Thinking content is returned separately as `reasoning_content`; tool calls use
`tool_calls`. Streaming chat can return final usage when
`stream_options.include_usage` is true. Chat and completion usage report the
prompt tokens reused from the prefix cache as
`prompt_tokens_details.cached_tokens`. The native `/generate` route accepts
`input_ids` or `text`, and a `sampling_params` object; its metadata includes
cached tokens and speculative work when used. `/generate` and OpenAI routes
have different response schemas.

Queue saturation returns 429 (`HIBANA_MAX_QUEUED` raises the queue
limit above the profile's, at least two batches). An unavailable engine
returns 503; a stream already in progress reports an SSE error. Client
disconnects cancel their requests. Cache flush acknowledges invalidation;
locked storage may remain until its readers finish, reported by
`flush_pending`.

The chat routes (`/v1/chat/completions`, `/v1/messages`) also tell the prefix cache where the prompt's last message
starts (`SamplingParams.message_boundary`, from one more render of the conversation without it). Each prefill places
a snapshot there, on its 64-token grid: the conversation's next turn keeps the messages before the last one, often
not its last tokens. Raw prompts (`/generate`, `/v1/completions`) report none.

## Refused tool calls

When a harness keeps refusing a tool call (Claude Code without permission answers "This command requires approval"),
the model sometimes retries it with small variations for minutes instead of reporting it, until the client gives up.
The server guards against it without keeping state, since the conversation comes back on
every turn ([hibana/api/refusal_guard.py](../hibana/api/refusal_guard.py)):

- A refusal is a tool result marked as an error (Anthropic `is_error`), or reading like a permission refusal, that
  repeats word for word for the same tool since the user's last message.
- From 3 such refusals a reminder follows them in the prompt: the call was refused N times, retrying will be refused
  again, finish without it and tell the user what is needed.
- From 8 the server ends the turn itself with a short message (`end_turn` / `finish_reason: stop`) instead of
  generating.
- `/get_server_info` counts both (`refusal_guard`); a request can send `refusal_guard: false` to turn it off.

## Constrained output

A JSON `response_format` or a `tool_choice` that requires a call (chat; `any`/`tool` on Anthropic Messages) is
enforced token by token with an [xgrammar](https://github.com/mlc-ai/xgrammar) grammar
([hibana/engine/grammar.py](../hibana/engine/grammar.py)), and speculative decoding stays on: after each
verification the drafted tokens are walked through the grammar on the host while the GPU verifies, the target's
verified rows are masked by the grammar state after each drafted prefix, and acceptance (exact, relaxed or rejection
sampling) runs on the masked rows, so a drafted token the grammar forbids is rejected and the correction is always
allowed. The drafted tokens reach the host right after drafting and the masks go up from pinned memory, so the walk
overlaps verification and device-resident acceptance stays on. The first token after prefill and plain decode
steps sample from the masked logits too. A grammar failure finishes that request (reason `grammar`), never the
engine.

- Thinking is free: the grammar applies from the first token after `</think>`. Leading whitespace (at most four
  characters) is allowed; whitespace runs inside JSON are capped at 24 characters.
- JSON schemas compile with xgrammar's `from_json_schema` (properties in the schema's order); a schema it cannot
  compile returns 400. `json_object` is any JSON object.
- Forced tool calls follow the XML call format the Qwen3.8 and Nemotron templates share, with the tools' function and
  parameter names; parameter values are free text (without `</`) and are cast by the usual tool-call parser. The
  parsed calls come back as `tool_calls` (`tool_use` blocks on Messages).
- A forced `tool_choice` cannot be combined with a JSON `response_format`; either needs `tools` / a schema.
- `/get_server_info` counts constrained requests by kind (`constrained`).
- Inkling 2 Mini rejects constrained requests (a JSON `response_format`, a required or named `tool_choice`) with 400:
  its turns are framed by tokens the grammar cannot emit.

## Images

Nemotron Super and Bolt serve their checkpoints' vision encoder (`HIBANA_VISION`, on for both), and the 27B and
Flash-Next theirs with `HIBANA_VISION=1` (below); `/get_server_info` reports `vision`. A chat message's content can
then hold images: OpenAI `image_url` parts (or `input_image`) with a `data:` URL, and on Messages `image` blocks with a
base64 source, in user turns and in `tool_result` content (an agent's screenshot is read, not replaced by a note). The
server fetches nothing. Images decode as vLLM decodes them, pixel for pixel: Pillow's raster formats on vLLM's
allowlist (PNG, JPEG, WebP, GIF's first frame, BMP, TIFF, AVIF and others; not
EPS or WMF), upright by their EXIF orientation, transparency composited over white. A 400 names the image that cannot be
read: an `http(s)` URL, data that is not one of those formats or does not decode, more than 32 MiB encoded or 64
megapixels, an image so narrow that its short side gets no patch (beyond about 13,000 : 1), or more than 100 images in a request. In a
tool result such an image becomes a note saying why (`[image omitted: ...]`) and the turn goes on.

Each image is resized to one tile of 16-pixel patches (between 1,024 and 13,312, keeping its aspect ratio) and costs a
quarter as many prompt tokens, plus `<img>` and `</img>`: 256 for a small image, about 2,040 for 1920 x 1080, at most
3,328. `usage` counts them, and `/v1/messages/count_tokens` includes them, from the images' headers only. Together with
the text they must fit the context. The template writes `<image>` for each image part (`<image N>` labels before each
when a message has several); `<image>`, `<img>` and `</img>` in a request's own text are read as text.

A request's image is decoded once by the server to check it; the engine decodes it again only when its span is to be
encoded, on a worker thread from the request's admission, so an image in a cached prefix is never decoded or encoded
again: a later turn that sends the same image resumes from the cached prefix, image included. The encode (about 30 ms
for a 1,024-patch tile, 0.7 s for a full one, on one GB10) runs on its own CUDA stream; while other requests decode, a
prefill chunk ends before an image still encoding, so their tokens keep coming. The checkpoint's video and audio inputs
are not served (`input_audio`, `file`, `video_url` and Messages `document` blocks are a 400, or a note inside a tool
result).

The 27B and Flash-Next serve their checkpoints' vision tower with `HIBANA_VISION=1` (off by default; 0.86 GiB of BF16
weights), and Qwen4 its own tower under the same protocol ([Qwen4](qwen4.md#images)).
An image is resized to multiples of 32 pixels between 65,536 pixels and `HIBANA_VISION_MAX_PIXELS` (default
16,777,216, the checkpoints' own) as their processors do, and costs one prompt token per 32 x 32 pixels, plus
`<|vision_start|>` and `<|vision_end|>`: 64 for a small image, about 2,040 for 1920 x 1080, at most 16,384. The
template writes `<|vision_start|><|image_pad|><|vision_end|>` for each image part; those strings in a request's own text
are read as text. Image tokens rotate by their row and column (the checkpoints' M-RoPE), so the text after an image
continues from its larger side, not its token count; the positions follow from the images' content, so cached prefixes
and the SSD tier resume them unchanged. An image must be followed by at least 4 prompt tokens (every template's turn
end is). The encode takes 0.09 s for 1,024 tokens, 0.76 s for 4,096 and 9.0 s for 16,384 on one GB10 (Qwen4's
tower: 0.10, 0.81 and 9.3 s); a lower `HIBANA_VISION_MAX_PIXELS` bounds it (and is part of each image's identity, so no
cached prefix crosses a change).

With thinking off the models sometimes still reason about an image and end it with `</think>`; as NVIDIA's reasoning
parser does, everything is then content.

## Anthropic Messages

`POST /v1/messages` translates the request into the chat input above and
runs the same path: template, reasoning and tool-call parsing, sampling
validation, the relaxed-acceptance default, `trace` and disconnect
cancellation. `POST /v1/messages/count_tokens` returns the exact rendered
prompt length as `{"input_tokens": N}`.

| Field | Supported behavior |
|---|---|
| `model` | Any string; the single target serves it and the response echoes it |
| `max_tokens` | Required; capped at the context left after the prompt, since clients size it for a larger window |
| `system` | A string or text blocks |
| `messages` | `user`, `assistant` and `system` turns (see below). Text; in assistant turns `thinking` (rendered as reasoning; signatures are not checked), `redacted_thinking` (dropped) and `tool_use`; in user turns `tool_result` with string or text-block content (a `tool_reference` block becomes the named tool's definition, a `<function>` line in a `<functions>` block), in order with the turn's text |
| `tools` | Custom tools become the chat tool schemas; typed server tools (`web_search_*` and similar) are dropped. A `defer_loading` tool is callable but left out of the template's tool list (unless every tool is deferred): the model sees it once a `tool_reference` names it, so loading it keeps the cached prefix |
| `tool_choice` | `auto` or omitted: unconstrained. `none`: as in chat. `any` / `{"type":"tool","name":...}`: constrained, as chat's `required` / named function (one or more calls to any tool / exactly one call to that tool, [constrained output](#constrained-output)); they need `tools`, and the name must be one of them |
| `thinking` | `enabled` or `adaptive` turn thinking on (`budget_tokens` is not enforced), `disabled` turns it off; omitted, `chat_template_kwargs.enable_thinking` decides, else the effort as in chat (`output_config.effort`, then `HIBANA_REASONING_EFFORT`), for `count_tokens` too |
| `output_config.effort` | As chat `reasoning_effort` (`none`: thinking off): Claude Code's default `high` is the template's `xhigh`, `/effort low` its `low` (the template's instruction only, not a token budget) |
| `temperature`, `top_p`, `top_k`, `stop_sequences`, `stream` | As the chat fields, except that an omitted `temperature` is Anthropic's 1.0 (with the chat defaults top_p 0.95 and top_k 20, Hibana's own), not greedy. Claude Code sends no sampling fields, and greedy thinking looped until `max_tokens` in its sessions |
| `trace`, `accept_top_k`, `accept_margin`, `accept_soft`, `chat_template_kwargs` | Hibana's extensions, as in chat |

`cache_control` markers are accepted and not acted on; the prefix cache
reuses shared prefixes regardless. `metadata`, other top-level fields,
`anthropic-version`, `anthropic-beta`, `x-api-key` and `?beta=true` are
ignored. HTTP 400 in Anthropic's error shape: `document` blocks, `image` blocks
on a target without image input ([images](#images)), other content block types, an unknown `tool_choice`
type, a forced `tool_choice` without `tools`, a `tool` choice without a name
or naming a tool not among them, a missing `max_tokens`, and a prompt that
fills the context (`prompt is too long: N tokens > M maximum`).
Queue saturation returns 429 `rate_limit_error`, an unavailable engine 503
`overloaded_error`, and a stream already in progress an `error` event.
`/get_server_info` counts dropped server tools under `messages_api`
(`hibana_messages_server_tools_ignored` in `/metrics`).

Content is ordered thinking (signature `hibana-unsigned`), text, then
`tool_use` blocks with parsed `input`. `stop_reason` is `end_turn`,
`max_tokens`, `stop_sequence` (with `stop_sequence`) or `tool_use`. Usage
reports the reused prefix as `cache_read_input_tokens` and the rest as
`input_tokens`; `cache_creation_input_tokens` is 0. A stream sends
`message_start`, `ping`, each block's start, deltas and stop (a thinking
block ends with its `signature_delta`; a tool call arrives whole as one
`input_json_delta`), then `message_delta` with the final usage and
`message_stop`. `message_start` counts the whole prompt as `input_tokens`
because the prefix match happens at admission.

To use Hibana from Claude Code, run `hibana launch claude` (interactive, or
with `claude` arguments such as `-p "..."`; it finds the serving target, `HIBANA_URL` picks another server). It
sets the variables below from Claude Code's gateway and model-configuration
docs and keeps its own config directory (`~/.claude-hibana`). Claude Code only accepts model IDs that contain
`claude` or `anthropic`; the server serves any name, so pick one that does:

```bash
export ANTHROPIC_BASE_URL=http://<host>:30001
export ANTHROPIC_AUTH_TOKEN=hibana                  # not checked
export ANTHROPIC_MODEL=claude-hibana-nemotron-3.5-super      # must contain "claude"
export ANTHROPIC_DEFAULT_HAIKU_MODEL=claude-hibana-nemotron-3.5-super   # background tasks and titles
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144        # the server's --context-length
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1   # no telemetry or update checks
claude
```

Claude Code sends system messages inside `messages` (its environment block
after the first user turn); they are rendered in place as user turns in
`<system-reminder>` tags, since the template accepts one leading system
message and moving them would change the cached prefix. Several leading
system messages (OpenAI clients such as OpenCode) are merged. The system block
that starts with `x-anthropic-billing-header:` (a hash of the session's first message) is not rendered, so a new
session in the same project resumes the system prompt and tools the previous one cached. It asks for
32,000 output tokens; the server caps `max_tokens` at the remaining context
and answers `prompt is too long` when a conversation fills it.
The OpenAI chat endpoint handles role `developer` the same way as `system`.

The API's supported controls are checked in `tests/unit/test_chat_controls.py`
and `tests/unit/test_messages_api.py`;
failure, disconnect and drain behavior has separate lifecycle tests. There are no
request-level cache controls.

### Pi

Configure [Pi's `models.json`](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md) with provider `hibana`, API `openai-completions`, base URL `http://127.0.0.1:30001/v1`, and any API key.
For Qwen3.8, use `compat: {"thinkingFormat": "qwen-chat-template"}` and a model with `id: "qwen38-27b-nvfp4"`, `reasoning: true`, and `maxTokens: 8192`.
Match `contextWindow` to the server's `context_length` from `GET /get_server_info`, then run `pi --provider hibana --model qwen38-27b-nvfp4`.
For subagents, follow the [official example](https://github.com/earendil-works/pi/tree/main/packages/coding-agent/examples/extensions/subagent) and pin each child's `model` to `hibana/qwen38-27b-nvfp4`.
