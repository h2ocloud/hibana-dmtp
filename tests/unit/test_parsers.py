import json

import pytest

from hibana.api.parsers.reasoning import ReasoningParser
from hibana.api.parsers.tools import parse_tool_calls


def test_reasoning_split_streaming_with_split_tag():
    p = ReasoningParser(in_reasoning=True)
    out = [p.feed(x) for x in ["I think", " so.</thi", "nk>\n\nThe answer", " is 4"]]
    assert p.reasoning == "I think so." and p.content == "\n\nThe answer is 4"
    assert out[0] == ("I think", "") and out[3] == ("", " is 4")


def test_reasoning_disabled_is_plain_content():
    p = ReasoningParser(in_reasoning=False)
    p.feed("Hello <think>not a tag here")  # tag not at start: content
    assert p.content.startswith("Hello") and p.reasoning == ""


def test_reasoning_explicit_start_tag():
    p = ReasoningParser(in_reasoning=False)
    p.feed("<think>hmm</think>ok")
    assert p.reasoning == "hmm" and p.content == "ok"


def test_tool_call_parse_with_schema_casts():
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]
    text = 'Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>'
    content, calls = parse_tool_calls(text, tools)
    assert content == "Let me check."
    assert len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"
    import json
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris", "days": 3}


@pytest.mark.parametrize("schema,text,want", [
    ({"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]}, '["x@y.z"]', ["x@y.z"]),
    ({"anyOf": [{"type": "array"}, {"type": "null"}]}, "null", None),
    ({"type": ["integer", "null"]}, "3", 3),
    ({"type": ["integer", "null"]}, "null", None),
    ({"oneOf": [{"type": "object"}, {"type": "null"}]}, '{"a": 1}', {"a": 1}),
    ({"anyOf": [{"type": "array"}, {"type": "null"}]}, "x@y.z", "x@y.z"),  # fits no type: the text, for the tool's error
    ({"anyOf": [{"type": "string"}, {"type": "array"}]}, '["a"]', '["a"]'),  # schema order: a string stays a string
    ({"type": "boolean"}, "maybe", "maybe"),
    ({"type": "string"}, "null", "null"),
    ({"type": "number"}, "100", 100),  # an integer written as one keeps its form in the arguments JSON
    ({"type": "number"}, "100.0", 100.0),
    ({"type": "number"}, "32.15", 32.15),
])
def test_tool_call_casts_optional_and_union_parameters(schema, text, want):
    """Optional[X] (anyOf / oneOf with null) and type lists cast to the first type the text reads as."""
    import json
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"p": schema}}}}]
    _, calls = parse_tool_calls(f"<tool_call>\n<function=f>\n<parameter=p>\n{text}\n</parameter>\n</function>\n</tool_call>", tools)
    assert json.loads(calls[0]["function"]["arguments"]) == {"p": want}
    assert calls[0]["function"]["arguments"] == json.dumps({"p": want}, ensure_ascii=False)


def test_no_tool_call_passthrough():
    content, calls = parse_tool_calls("plain answer", None)
    assert content == "plain answer" and calls == []


CALL = "<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"


def feed_all(p, text, size):
    out = [p.feed(text[i:i + size]) for i in range(0, len(text), size)] + [p.finish()]
    return "".join(r for r, _ in out), "".join(c for _, c in out)


@pytest.mark.parametrize("size", [1, 3, 1000])
def test_tool_call_in_unclosed_reasoning_is_content(size):
    """The turn ends inside reasoning with a complete call; the call is content, the rest stays reasoning."""
    p = ReasoningParser(in_reasoning=True, tools=True)
    assert feed_all(p, "Check the files.\n\n" + CALL, size) == ("Check the files.\n\n", CALL)
    assert (p.reasoning, p.content) == ("Check the files.\n\n", CALL)


@pytest.mark.parametrize("size", [1, 3, 1000])
def test_tool_call_drafted_in_closed_reasoning_stays_reasoning(size):
    p = ReasoningParser(in_reasoning=True, tools=True)
    text = "Maybe " + CALL + " no.</think>\n\nDone."
    assert feed_all(p, text, size) == ("Maybe " + CALL + " no.", "\n\nDone.")


@pytest.mark.parametrize("tools,text", [
    (False, "Thinking " + CALL),                        # no tools offered: stays reasoning
    (True, "Thinking <tool_call>\n<function=Bash>"),    # cut off mid-call (max_tokens): still reasoning
])
def test_unclosed_reasoning_otherwise_stays_reasoning(tools, text):
    p = ReasoningParser(in_reasoning=True, tools=tools)
    assert feed_all(p, text, 2) == (text, "")


INKLING_TURN = ('<|message_model|><|content_thinking|>Need the tool.<|end_message|><|message_model|><|content_text|>Let me check.<|end_message|>'
                '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris","days":3}}<|end_message|>')


@pytest.mark.parametrize("step", [1, 5, 1000])
def test_inkling_turn_splits_at_any_chunking(step):
    """Inkling frames its turn with tokens: thinking is reasoning, text is content, a tool's name header is dropped
    and its {"name", "args"} call becomes a block the tool parser reads, however the text arrives."""
    from hibana.api.parsers.inkling import InklingParser
    p = InklingParser()
    deltas = [p.feed(INKLING_TURN[i:i + step]) for i in range(0, len(INKLING_TURN), step)] + [p.finish()]
    assert "".join(r for r, _ in deltas) == p.reasoning == "Need the tool."
    assert "".join(c for _, c in deltas) == p.content and p.content.startswith("Let me check.<tool_call>")
    content, calls = parse_tool_calls(p.content, None)
    assert content == "Let me check." and json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris", "days": 3}
    assert calls[0]["function"]["name"] == "get_weather"


def test_inkling_text_keeps_what_is_not_a_token():
    from hibana.api.parsers.inkling import InklingParser
    p = InklingParser()
    for piece in ("<|message_model|><|content_text|>a <", "| b <|x|> c<", "|end_message|>"):
        p.feed(piece)
    p.finish()
    assert p.content == "a <| b <|x|> c" and p.reasoning == ""


@pytest.mark.parametrize("body, expected", [
    ('{"args": {"city": "Paris"}}', ("get_weather", {"city": "Paris"})),  # the header names the tool
    ('{"name": "get_weather", "arguments": {"city": "Paris"}}', ("get_weather", {"city": "Paris"})),
    ('{"name": "get_weather", "args": "{\\"city\\": \\"Paris\\"}"}', ("get_weather", {"city": "Paris"})),
    ('{"name": "get_weather", "args": ["Paris"]}', None),
    ('{"name": "get_weather", "args": {"city": "Par', None),  # cut off at max_tokens
])
def test_inkling_tool_call_that_is_not_one_stays_in_the_content(body, expected):
    from hibana.api.parsers.inkling import InklingParser
    p = InklingParser()
    p.feed("<|message_model|><|content_text|>Checking.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>" + body)
    if expected is not None:
        p.feed("<|end_message|>")
    p.finish()
    content, calls = parse_tool_calls(p.content, None)
    if expected is None:
        assert calls == [] and content == "Checking." + body
    else:
        assert content == "Checking." and len(calls) == 1
        assert (calls[0]["function"]["name"], json.loads(calls[0]["function"]["arguments"])) == expected


def test_inkling_another_roles_message_ends_the_turn():
    from hibana.api.parsers.inkling import InklingParser
    p = InklingParser()
    p.feed("<|message_model|><|content_text|>Hi.<|end_message|><|message_user|><|content_text|>more"
           "<|end_message|><|message_model|><|content_text|>not the model's")
    p.finish()
    assert p.content == "Hi." and p.reasoning == ""
