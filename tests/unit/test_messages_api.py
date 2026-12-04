"""Anthropic Messages API: request translation onto the chat path, content
blocks, stop reasons, stream events and errors."""
import asyncio
import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from hibana.api import messages as messages_api
from hibana.api.server import create_app
from hibana.engine.loop import EngineUnavailable
from hibana.engine.scheduler import QueueFull

TOOLS = [{'name': 'get_weather', 'description': 'Weather for a city',
          'input_schema': {'type': 'object', 'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}}}}]
CALL = '<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>'


# One ID per character, except that tags are single tokens as in the real vocabulary.
TAGS = ['<tool_call>', '</tool_call>', '<think>', '</think>']
TAG_SPLIT = re.compile('(' + '|'.join(map(re.escape, TAGS)) + ')')


def encode(text):
    return [0x110000 + TAGS.index(piece) if piece in TAGS else ord(c)
            for piece in TAG_SPLIT.split(text) for c in ([piece] if piece in TAGS else piece)]


def decode(ids, **kwargs):
    return ''.join(TAGS[i - 0x110000] if i >= 0x110000 else chr(i) for i in ids)


def render(messages, enable_thinking=False, tools=None, **kwargs):
    return 'prompt' + ('<think>\n' if enable_thinking else '')


def fake_engine(output='', reason='stop', chunk=3, prefix_len=0):
    queue = asyncio.Queue()
    ids = encode(output)
    parts = [ids[i:i + chunk] for i in range(0, len(ids), chunk)] or [[]]
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        queue.put_nowait((part, last, reason if last else None))
    ticket = SimpleNamespace(queue=queue, req=SimpleNamespace(prefix_len=prefix_len))
    return SimpleNamespace(submit=AsyncMock(return_value=ticket), cancel=Mock(), stats=lambda: {},
                           sched=SimpleNamespace(ex=SimpleNamespace(spec=None)))


def fake_app(engine, describe=None, grammars=None):
    tok = SimpleNamespace(encode=Mock(side_effect=encode), decode=decode)
    tmpl = SimpleNamespace(render=Mock(side_effect=render))
    return create_app(engine, tok, tmpl, describe or {}, grammars=grammars), tmpl


def body(**fields):
    return {'model': 'claude-sonnet-4-5', 'max_tokens': 256,
            'messages': [{'role': 'user', 'content': 'hello'}], **fields}


def post(payload, output='', reason='stop', path='/v1/messages', describe=None, grammars=None, **kwargs):
    async def scenario():
        engine = fake_engine(output, reason, **kwargs)
        app, tmpl = fake_app(engine, describe, grammars)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test') as client:
            response = await client.post(path, json=payload)
        return response, engine, tmpl
    return asyncio.run(scenario())


def sse_events(text):
    events = []
    for chunk in text.strip().split('\n\n'):
        name, data = chunk.split('\n')
        assert name.startswith('event: ') and data.startswith('data: ')
        event = json.loads(data[len('data: '):])
        assert event['type'] == name[len('event: '):]
        events.append(event)
    return events


def rendered_messages(tmpl):
    return tmpl.render.call_args.args[0]


# ---- request translation ----
def test_string_and_block_system_prompts():
    _, _, tmpl = post(body(system='Be brief.'))
    assert rendered_messages(tmpl)[0] == {'role': 'system', 'content': 'Be brief.'}
    blocks = [{'type': 'text', 'text': 'You are a CLI.', 'cache_control': {'type': 'ephemeral'}},
              {'type': 'text', 'text': ' Be brief.'}]
    _, _, tmpl = post(body(system=blocks))
    assert rendered_messages(tmpl)[0] == {'role': 'system', 'content': [
        {'type': 'text', 'text': 'You are a CLI.'}, {'type': 'text', 'text': ' Be brief.'}]}
    _, _, tmpl = post(body())
    assert rendered_messages(tmpl)[0]['role'] == 'user'


def test_claude_code_billing_header_is_not_rendered():
    """The per-session hash at the system prompt's start would keep two sessions from sharing their cached prefix."""
    blocks = [{'type': 'text', 'text': 'x-anthropic-billing-header: cc_version=2.1.306.fa0; cc_entrypoint=sdk-cli;'},
              {'type': 'text', 'text': 'You are a CLI.'}]
    _, _, tmpl = post(body(system=blocks))
    assert rendered_messages(tmpl)[0] == {'role': 'system', 'content': [{'type': 'text', 'text': 'You are a CLI.'}]}
    _, _, tmpl = post(body(system=blocks[:1]))
    assert rendered_messages(tmpl)[0]['role'] == 'user'


def test_tool_history_translates_in_order():
    turns = [
        {'role': 'user', 'content': 'weather?'},
        {'role': 'assistant', 'content': [
            {'type': 'thinking', 'thinking': 'Call the tool.', 'signature': messages_api.SIGNATURE},
            {'type': 'redacted_thinking', 'data': 'opaque'},
            {'type': 'text', 'text': 'Checking.'},
            {'type': 'tool_use', 'id': 'toolu_1', 'name': 'get_weather', 'input': {'city': 'Paris'}},
            {'type': 'tool_use', 'id': 'toolu_2', 'name': 'get_weather', 'input': {'city': 'Rome'}}]},
        {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': 'toolu_1', 'content': 'sunny'},
            {'type': 'tool_result', 'tool_use_id': 'toolu_2', 'is_error': True,
             'content': [{'type': 'text', 'text': 'no '}, {'type': 'text', 'text': 'data'}]},
            {'type': 'text', 'text': 'and tomorrow?'}]},
        {'role': 'user', 'content': [{'type': 'text', 'text': 'first'}, {'type': 'tool_result', 'tool_use_id': 'x'}]},
    ]
    _, _, tmpl = post(body(messages=turns, tools=TOOLS))
    assert rendered_messages(tmpl) == [
        {'role': 'user', 'content': 'weather?'},
        {'role': 'assistant', 'content': [{'type': 'text', 'text': 'Checking.'}], 'reasoning_content': 'Call the tool.',
         'tool_calls': [{'id': 'toolu_1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': {'city': 'Paris'}}},
                        {'id': 'toolu_2', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': {'city': 'Rome'}}}]},
        {'role': 'tool', 'tool_call_id': 'toolu_1', 'content': 'sunny', 'is_error': False},
        {'role': 'tool', 'tool_call_id': 'toolu_2', 'content': [{'type': 'text', 'text': 'no '}, {'type': 'text', 'text': 'data'}], 'is_error': True},
        {'role': 'user', 'content': [{'type': 'text', 'text': 'and tomorrow?'}]},
        {'role': 'user', 'content': [{'type': 'text', 'text': 'first'}]},
        {'role': 'tool', 'tool_call_id': 'x', 'content': '', 'is_error': False},
    ]
    assert tmpl.render.call_args.kwargs['tools'] == [{'type': 'function', 'function': {
        'name': 'get_weather', 'description': 'Weather for a city', 'parameters': TOOLS[0]['input_schema']}}]


@pytest.mark.parametrize('stream', [False, True])
def test_media_in_a_tool_result_becomes_a_note(stream):
    """An image a tool returned (Claude Code reading a PNG) is a text note, not a 400 that ends the session.
    Media the user sends is still rejected (test_invalid_requests_return_anthropic_errors)."""
    turns = [{'role': 'user', 'content': 'what is on the board?'},
             {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'toolu_1', 'name': 'Read', 'input': {'path': 'board.png'}}]},
             {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'toolu_1', 'content': [
                 {'type': 'text', 'text': 'board.png:'}, {'type': 'image', 'source': {'type': 'base64', 'data': 'iVBOR'}},
                 {'type': 'document', 'source': {}}]}]}]
    response, _, tmpl = post(body(messages=turns, stream=stream), 'I cannot see images.')
    assert response.status_code == 200
    assert rendered_messages(tmpl)[-1] == {'role': 'tool', 'tool_call_id': 'toolu_1', 'is_error': False, 'content': [
        {'type': 'text', 'text': 'board.png:'},
        {'type': 'text', 'text': '[image omitted: this model reads text only and cannot see it]'},
        {'type': 'text', 'text': '[document omitted: this model reads text only and cannot see it]'}]}


def test_deferred_tools_load_through_tool_references():
    """Claude Code's ToolSearch answers with tool_reference blocks (a 400 ended the session): each run
    becomes the tools' definitions in the result, and deferred tools stay callable but out of the template's list,
    so loading one keeps the rendered tool list and the cached prefix as they were."""
    notebook = {'name': 'NotebookEdit', 'description': 'Edit a cell', 'defer_loading': True,
                'input_schema': {'type': 'object', 'properties': {'cell': {'type': 'integer'}}}}
    placeholder = {'name': 'DeferredToolPlaceholder', 'description': 'never call this tool', 'defer_loading': True,
                   'input_schema': {'type': 'object', 'properties': {}}}
    turns = [{'role': 'user', 'content': 'edit cell 2'},
             {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'toolu_1', 'name': 'ToolSearch',
                                                'input': {'query': 'select:NotebookEdit,get_weather,Gone'}}]},
             {'role': 'user', 'content': [
                 {'type': 'tool_result', 'tool_use_id': 'toolu_1', 'content': [
                     {'type': 'text', 'text': 'Found:'}, {'type': 'tool_reference', 'tool_name': 'NotebookEdit'},
                     {'type': 'tool_reference', 'tool_name': 'get_weather'}, {'type': 'tool_reference', 'tool_name': 'Gone'}]},
                 {'type': 'text', 'text': 'Tool loaded.'}]}]
    call = CALL.replace('get_weather', 'NotebookEdit').replace('city', 'cell').replace('Paris', '2').replace(
        '<parameter=days>\n2\n</parameter>\n', '')
    response, _, tmpl = post(body(messages=turns, tools=[*TOOLS, notebook, placeholder], thinking={'type': 'disabled'}), call)
    assert [t['function']['name'] for t in tmpl.render.call_args.kwargs['tools']] == ['get_weather']
    fn = {'name': 'NotebookEdit', 'description': 'Edit a cell', 'parameters': notebook['input_schema']}
    weather = {'name': 'get_weather', 'description': 'Weather for a city', 'parameters': TOOLS[0]['input_schema']}
    assert rendered_messages(tmpl)[-2] == {'role': 'tool', 'tool_call_id': 'toolu_1', 'is_error': False, 'content': [
        {'type': 'text', 'text': 'Found:'},
        {'type': 'text', 'text': f'<functions>\n<function>{json.dumps(fn)}</function>\n<function>{json.dumps(weather)}</function>\n'
                                 "[tool 'Gone' is not among the request's tools]\n</functions>"}]}
    [block] = response.json()['content']  # a deferred tool's call is parsed against its schema
    assert block['name'] == 'NotebookEdit' and block['input'] == {'cell': 2}
    request = messages_api.parse_request(body(tools=[placeholder]))  # all deferred: listed, to teach the call format
    assert messages_api.shown_tools(request.tools, request.deferred) == request.tools


def test_cache_breakpoints_and_server_tools_are_recorded():
    request = messages_api.parse_request({
        'system': [{'type': 'text', 'text': 'a'}, {'type': 'text', 'text': 'b', 'cache_control': {'type': 'ephemeral'}}],
        'tools': [{**TOOLS[0], 'cache_control': {'type': 'ephemeral'}}, {'type': 'web_search_20250305', 'name': 'web_search'}],
        'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'q', 'cache_control': {'type': 'ephemeral'}}]}]})
    assert request.cache_breakpoints == [('system', 1), ('messages', 0, 0), ('tools', 0)]
    assert request.ignored_tools == 1 and len(request.tools) == 1


@pytest.mark.parametrize('thinking,kwargs,expected', [
    ({'type': 'enabled', 'budget_tokens': 1024}, None, True),
    ({'type': 'adaptive'}, None, True),
    ({'type': 'disabled'}, None, False),
    (None, None, True),  # the chat route's default
    (None, {'enable_thinking': False}, False),
    ({'type': 'enabled', 'budget_tokens': 1024}, {'enable_thinking': False, 'reasoning_effort': 'low'}, True),
])
def test_thinking_switch(thinking, kwargs, expected):
    fields = {}
    if thinking is not None:
        fields['thinking'] = thinking
    if kwargs is not None:
        fields['chat_template_kwargs'] = kwargs
    response, _, tmpl = post(body(**fields), 'Hmm.\n</think>\n\nHi.' if expected else 'Hi.')
    assert response.status_code == 200, response.text
    assert tmpl.render.call_args.kwargs['enable_thinking'] is expected
    if kwargs and 'reasoning_effort' in kwargs:
        assert tmpl.render.call_args.kwargs['reasoning_effort'] == 'low'
    content = response.json()['content']
    if expected:
        assert content == [{'type': 'thinking', 'thinking': 'Hmm.', 'signature': messages_api.SIGNATURE},
                           {'type': 'text', 'text': 'Hi.'}]
    else:
        assert content == [{'type': 'text', 'text': 'Hi.'}]


def test_unknown_fields_headers_and_query_are_ignored():
    async def scenario():
        engine = fake_engine('ok')
        app, _ = fake_app(engine)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test') as client:
            response = await client.post('/v1/messages?beta=true', json=body(
                thinking={'type': 'disabled'}, metadata={'user_id': 'u'}, betas=['x'], context_management={'edits': []}, service_tier='auto',
                tool_choice={'type': 'auto', 'disable_parallel_tool_use': True}),
                headers={'anthropic-version': '2023-06-01', 'anthropic-beta': 'fine-grained-tool-streaming-2025-05-14',
                         'x-api-key': 'unused'})
        assert response.status_code == 200, response.text
        assert response.json()['content'] == [{'type': 'text', 'text': 'ok'}]
    asyncio.run(scenario())


def test_sampling_fields_and_extensions_reach_the_engine():
    response, engine, _ = post(body(temperature=0.5, top_p=0.9, top_k=40, stop_sequences=['END'], trace=False))
    assert response.status_code == 200
    params = engine.submit.await_args.args[1]
    assert (params.temperature, params.top_p, params.top_k, params.max_new_tokens, params.trace) == (0.5, 0.9, 40, 256, False)
    _, engine, _ = post(body(temperature=0, accept_top_k=3, accept_margin=0.5))
    params = engine.submit.await_args.args[1]
    assert (params.accept_top_k, params.accept_margin, params.trace) == (3, 0.5, True)


def test_omitted_sampling_fields_sample_like_anthropic():
    """No sampling fields (Claude Code sends none) is Anthropic's temperature 1 with the models' top_p and top_k, not greedy."""
    _, engine, _ = post(body())
    params = engine.submit.await_args.args[1]
    assert (params.temperature, params.top_p, params.top_k, params.greedy) == (1.0, 0.95, 20, False)


def test_max_tokens_is_capped_by_the_context():
    _, engine, _ = post(body(max_tokens=32000), describe={'context_length': 100})
    assert engine.submit.await_args.args[1].max_new_tokens == 100 - len(encode(render([], enable_thinking=True)))
    response, engine, _ = post(body(max_tokens=10), describe={'context_length': 8})
    assert response.status_code == 400
    assert response.json()['error']['message'] == 'prompt is too long: 8 tokens > 7 maximum'
    engine.submit.assert_not_awaited()


def test_model_is_echoed():
    response, _, _ = post(body(model='claude-opus-4-1'), 'ok')
    assert response.json()['model'] == 'claude-opus-4-1'
    response, _, _ = post({'max_tokens': 5, 'messages': [{'role': 'user', 'content': 'hi'}]}, 'ok')
    assert response.json()['model'] == 'RadixArk/Qwen3.8-27B-NVFP4'


# ---- rejections ----
@pytest.mark.parametrize('payload,message', [
    (body(max_tokens=None), 'max_tokens'),
    ({k: v for k, v in body().items() if k != 'max_tokens'}, 'max_tokens'),
    (body(max_tokens=0), 'max_new_tokens'),
    (body(messages=[]), 'messages'),
    (body(messages=[{'role': 'tool', 'content': 'x'}]), 'role'),
    (body(messages=[{'role': 'user', 'content': [{'type': 'image', 'source': {}}]}]), 'text-only'),
    (body(messages=[{'role': 'user', 'content': [{'type': 'document', 'source': {}}]}]), 'text-only'),
    (body(system=[{'type': 'image', 'source': {}}]), 'text-only'),
    (body(messages=[{'role': 'user', 'content': [{'type': 'search_result'}]}]), "'search_result'"),
    (body(messages=[{'role': 'user', 'content': [{'type': 'tool_use', 'name': 'x', 'input': {}}]}]), "'tool_use'"),
    (body(thinking={'type': 'sometimes'}), 'thinking'),
    (body(tools=[{'name': 'x'}]), 'input_schema'),
    (body(tool_choice={'type': 'required'}), 'tool_choice'),
    (body(stop_sequences=['']), 'stop'),
    (body(temperature=-1), 'temperature'),
])
@pytest.mark.parametrize('stream', [False, True])
def test_invalid_requests_return_anthropic_errors(payload, message, stream):
    response, engine, _ = post({**payload, 'stream': stream})
    assert response.status_code == 400
    assert response.json()['type'] == 'error'
    assert response.json()['error']['type'] == 'invalid_request_error'
    assert message in response.json()['error']['message']
    engine.submit.assert_not_awaited()


def test_non_object_body_is_rejected():
    async def scenario():
        app, _ = fake_app(fake_engine())
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test') as client:
            for content in (b'not json', b'[1, 2]'):
                response = await client.post('/v1/messages', content=content)
                assert response.status_code == 400
                assert response.json()['error']['type'] == 'invalid_request_error'
    asyncio.run(scenario())


def test_forced_tool_choice_is_constrained_and_counted():
    from tests.unit.test_grammar import PIECES, STOP, ID, V
    from hibana.engine.grammar import Grammars
    grammars = Grammars(PIECES, V, [STOP], ID['</think>'], byte_level=False)
    for choice in ({'type': 'any'}, {'type': 'tool', 'name': 'get_weather'}):
        response, engine, _ = post(body(tools=TOOLS, tool_choice=choice), 'ok', grammars=grammars)
        assert response.status_code == 200
        assert engine.submit.await_args.args[1].constraint.kind == 'tool_call'
    for bad, match in (({'type': 'tool'}, 'needs a name'), ({'type': 'tool', 'name': 'other'}, 'not among the tools')):
        response, engine, _ = post(body(tools=TOOLS, tool_choice=bad), 'ok', grammars=grammars)
        assert response.status_code == 400 and match in response.json()['error']['message']
        engine.submit.assert_not_awaited()
    response, _, _ = post(body(tool_choice={'type': 'any'}), 'ok', grammars=grammars)
    assert response.status_code == 400 and 'needs tools' in response.json()['error']['message']

    async def scenario():  # counted per kind; server tools are still dropped
        engine = fake_engine('ok')
        app, tmpl = fake_app(engine, grammars=grammars)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test') as client:
            response = await client.post('/v1/messages', json=body(tools=[*TOOLS, {'type': 'web_search_20250305', 'name': 'web_search'}],
                                                                   tool_choice={'type': 'any'}))
            assert response.status_code == 200
            assert [t['function']['name'] for t in tmpl.render.call_args.kwargs['tools']] == ['get_weather']
            info = (await client.get('/get_server_info')).json()
            assert info['constrained']['tool_call'] == 1 and info['messages_api']['server_tools_ignored'] == 1
    asyncio.run(scenario())


def test_tool_choice_none_drops_tool_schemas():
    response, _, tmpl = post(body(tools=TOOLS, tool_choice={'type': 'none'}, thinking={'type': 'disabled'}), 'Sure. ' + CALL)
    assert tmpl.render.call_args.kwargs['tools'] is None
    assert response.json()['stop_reason'] == 'end_turn'
    assert [b['type'] for b in response.json()['content']] == ['text']


@pytest.mark.parametrize('stream', [False, True])
def test_queue_full_and_engine_unavailable(stream):
    for error, status, kind in ((QueueFull('queue full'), 429, 'rate_limit_error'),
                                (EngineUnavailable('engine unavailable'), 503, 'overloaded_error')):
        async def scenario():
            engine = fake_engine()
            engine.submit = AsyncMock(side_effect=error)
            app, _ = fake_app(engine)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test') as client:
                return await client.post('/v1/messages', json=body(stream=stream))
        response = asyncio.run(scenario())
        assert response.status_code == status
        assert response.json() == {'type': 'error', 'error': {'type': kind, 'message': str(error)}}


def test_engine_failure_mid_stream_sends_an_error_event():
    events = sse_events(post(body(stream=True), 'partial', reason='error', chunk=100)[0].text)
    assert [e['type'] for e in events] == ['message_start', 'ping', 'error']
    assert events[-1]['error']['type'] == 'overloaded_error'


# ---- responses ----
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('output,reason,stop_reason,stop_sequence,fields', [
    ('Hello.', 'stop', 'end_turn', None, {}),
    ('Hello there', 'length', 'max_tokens', None, {}),
    ('alpha END beta', 'stop', 'stop_sequence', 'END', {'stop_sequences': ['NEVER', 'END']}),
    ('Checking.\n\n' + CALL, 'stop', 'tool_use', None, {'tools': TOOLS}),
])
def test_stop_reasons(stream, output, reason, stop_reason, stop_sequence, fields):
    response, engine, _ = post(body(stream=stream, thinking={'type': 'disabled'}, **fields), output, reason, prefix_len=2)
    assert response.status_code == 200
    usage = {'input_tokens': len('prompt') - 2, 'output_tokens': len(encode(output)) if reason != 'stop' or not stop_sequence
             else len('alpha END'), 'cache_creation_input_tokens': 0, 'cache_read_input_tokens': 2}
    if stream:
        events = sse_events(response.text)
        delta = events[-2]
        assert delta['type'] == 'message_delta'
        assert delta['delta'] == {'stop_reason': stop_reason, 'stop_sequence': stop_sequence}
        assert delta['usage']['cache_read_input_tokens'] == 2 and delta['usage']['input_tokens'] == usage['input_tokens']
        text = ''.join(e['delta']['text'] for e in events if e['type'] == 'content_block_delta' and e['delta']['type'] == 'text_delta')
    else:
        result = response.json()
        assert (result['stop_reason'], result['stop_sequence']) == (stop_reason, stop_sequence)
        assert result['usage'] == usage
        text = ''.join(b['text'] for b in result['content'] if b['type'] == 'text')
    assert text == {'tool_use': 'Checking.', 'stop_sequence': 'alpha'}.get(stop_reason, output)
    if stop_sequence:
        engine.cancel.assert_called()


def test_tool_use_block():
    result = post(body(tools=TOOLS, thinking={'type': 'disabled'}), CALL)[0].json()
    assert result['stop_reason'] == 'tool_use'
    [block] = result['content']
    assert block['type'] == 'tool_use' and block['id'].startswith('toolu_') and block['name'] == 'get_weather'
    assert block['input'] == {'city': 'Paris', 'days': 2}
    assert result['id'].startswith('msg_') and result['type'] == 'message' and result['role'] == 'assistant'


@pytest.mark.parametrize('chunk', [1, 4, 1000])
def test_stream_event_sequence(chunk):
    output = '\nLet me look.\n</think>\n\nChecking now.\n\n' + CALL
    response, _, _ = post(body(stream=True, tools=TOOLS, thinking={'type': 'enabled', 'budget_tokens': 1024}),
                          output, chunk=chunk, prefix_len=1)
    assert response.headers['content-type'].startswith('text/event-stream')
    events = sse_events(response.text)
    kinds = [e['type'] if e['type'] != 'content_block_delta' else e['delta']['type'] for e in events]
    squeezed = [k for i, k in enumerate(kinds) if i == 0 or k != kinds[i - 1]]
    assert squeezed == ['message_start', 'ping',
                        'content_block_start', 'thinking_delta', 'signature_delta', 'content_block_stop',
                        'content_block_start', 'text_delta', 'content_block_stop',
                        'content_block_start', 'input_json_delta', 'content_block_stop',
                        'message_delta', 'message_stop']
    start = events[0]['message']
    assert start['content'] == [] and start['model'] == 'claude-sonnet-4-5' and start['stop_reason'] is None
    assert start['usage']['input_tokens'] == len(encode(render([], enable_thinking=True))) and start['usage']['output_tokens'] == 0
    starts = [e for e in events if e['type'] == 'content_block_start']
    assert [s['index'] for s in starts] == [0, 1, 2]
    assert starts[0]['content_block'] == {'type': 'thinking', 'thinking': '', 'signature': ''}
    assert starts[1]['content_block'] == {'type': 'text', 'text': ''}
    assert starts[2]['content_block']['type'] == 'tool_use' and starts[2]['content_block']['input'] == {}
    deltas = [e['delta'] for e in events if e['type'] == 'content_block_delta']
    assert ''.join(d.get('thinking', '') for d in deltas) == 'Let me look.'
    assert ''.join(d.get('text', '') for d in deltas) == 'Checking now.'
    assert [d['signature'] for d in deltas if d['type'] == 'signature_delta'] == [messages_api.SIGNATURE]
    assert json.loads(''.join(d.get('partial_json', '') for d in deltas)) == {'city': 'Paris', 'days': 2}
    assert events[-2]['delta']['stop_reason'] == 'tool_use' and events[-2]['usage']['output_tokens'] == len(encode(output))


def test_whitespace_only_output_has_no_blocks():
    result = post(body(thinking={'type': 'disabled'}), '\n\n')[0].json()
    assert result['content'] == [] and result['stop_reason'] == 'end_turn'
    events = sse_events(post(body(stream=True, thinking={'type': 'disabled'}), '\n\n')[0].text)
    assert [e['type'] for e in events] == ['message_start', 'ping', 'message_delta', 'message_stop']


# ---- count_tokens ----
def test_count_tokens_matches_the_rendered_prompt():
    payload = {'model': 'claude-haiku', 'messages': [{'role': 'user', 'content': 'hi'}], 'tools': TOOLS,
               'tool_choice': {'type': 'any'}, 'thinking': {'type': 'enabled', 'budget_tokens': 10}}
    response, engine, tmpl = post(payload, path='/v1/messages/count_tokens')
    assert response.json() == {'input_tokens': len(encode(render([], enable_thinking=True)))}
    assert tmpl.render.call_args.kwargs['tools'] is not None
    engine.submit.assert_not_awaited()
    response, _, _ = post({**payload, 'messages': [{'role': 'user', 'content': [{'type': 'image'}]}]}, path='/v1/messages/count_tokens')
    assert response.status_code == 400 and response.json()['error']['type'] == 'invalid_request_error'


# ---- cancellation ----
@pytest.mark.parametrize('stream', [False, True])
def test_client_disconnect_cancels_the_request(stream):
    async def scenario():
        queue = asyncio.Queue()  # the engine never produces output
        ticket = SimpleNamespace(queue=queue, req=SimpleNamespace(prefix_len=0))
        engine = SimpleNamespace(submit=AsyncMock(return_value=ticket), cancel=Mock())
        app, _ = fake_app(engine)
        payload = json.dumps(body(stream=stream)).encode()
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {'type': 'http.request', 'body': payload, 'more_body': False}
            return {'type': 'http.disconnect'}

        async def send(message):
            pass

        scope = {'type': 'http', 'asgi': {'version': '3.0'}, 'http_version': '1.1', 'method': 'POST',
                 'scheme': 'http', 'path': '/v1/messages', 'raw_path': b'/v1/messages', 'query_string': b'',
                 'root_path': '', 'headers': [(b'content-type', b'application/json')],
                 'client': ('test', 1), 'server': ('test', 80)}
        await asyncio.wait_for(app(scope, receive, send), 5)
        engine.cancel.assert_called_with(ticket)
    asyncio.run(scenario())


# ---- the real template: identical to the equivalent OpenAI chat request ----
def test_rendering_matches_the_openai_route(snapshot):
    from hibana.api.chat_template import ChatTemplate
    from hibana.tokenizer import SnapshotTokenizer

    tok, tmpl = SnapshotTokenizer(snapshot), ChatTemplate(snapshot)
    anthropic = {
        'model': 'claude-sonnet-4-5', 'max_tokens': 64, 'thinking': {'type': 'enabled', 'budget_tokens': 32},
        'system': [{'type': 'text', 'text': 'You are a helper.', 'cache_control': {'type': 'ephemeral'}},
                   {'type': 'text', 'text': ' Be brief.'}],
        'tools': TOOLS,
        'messages': [
            {'role': 'user', 'content': "What's the weather in Paris?"},
            {'role': 'assistant', 'content': [
                {'type': 'thinking', 'thinking': 'I should call the tool.', 'signature': messages_api.SIGNATURE},
                {'type': 'text', 'text': 'Checking.'},
                {'type': 'tool_use', 'id': 'toolu_1', 'name': 'get_weather', 'input': {'city': 'Paris', 'days': 2}}]},
            {'role': 'user', 'content': [
                {'type': 'tool_result', 'tool_use_id': 'toolu_1', 'content': 'sunny'},
                {'type': 'text', 'text': 'Thanks, and tomorrow?'}]}]}
    openai = {
        'max_tokens': 64, 'chat_template_kwargs': {'enable_thinking': True},
        'tools': [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather for a city',
                                                    'parameters': TOOLS[0]['input_schema']}}],
        'messages': [
            {'role': 'system', 'content': [{'type': 'text', 'text': 'You are a helper.'}, {'type': 'text', 'text': ' Be brief.'}]},
            {'role': 'user', 'content': "What's the weather in Paris?"},
            {'role': 'assistant', 'content': [{'type': 'text', 'text': 'Checking.'}],
             'reasoning_content': 'I should call the tool.',
             'tool_calls': [{'id': 'toolu_1', 'type': 'function',
                             'function': {'name': 'get_weather', 'arguments': {'city': 'Paris', 'days': 2}}}]},
            {'role': 'tool', 'tool_call_id': 'toolu_1', 'content': 'sunny'},
            {'role': 'user', 'content': [{'type': 'text', 'text': 'Thanks, and tomorrow?'}]}]}

    async def scenario():
        prompts = {}
        for path, payload in (('/v1/messages', anthropic), ('/v1/chat/completions', openai)):
            engine = fake_engine('ok')
            app = create_app(engine, tok, tmpl, {})
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test') as client:
                response = await client.post(path, json=payload)
                assert response.status_code == 200, response.text
                if path == '/v1/messages':
                    count = (await client.post('/v1/messages/count_tokens', json=anthropic)).json()['input_tokens']
            prompts[path] = engine.submit.await_args.args[0]
        return prompts, count

    prompts, count = asyncio.run(scenario())
    ids = prompts['/v1/messages']
    assert ids == prompts['/v1/chat/completions'] and count == len(ids)
    text = tok.decode(ids, skip_special_tokens=False)
    assert 'You are a helper. Be brief.' in text
    assert '<think>\nI should call the tool.\n</think>\n\nChecking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis' in text
    assert '<|im_start|>user\n<tool_response>\nsunny\n</tool_response><|im_end|>\n<|im_start|>user\nThanks, and tomorrow?<|im_end|>' in text
    assert text.endswith('<|im_start|>assistant\n<think>\n')


def test_openai_string_tool_arguments_render_like_objects(snapshot):
    # OpenAI clients (OpenCode, Cline, Aider) send earlier calls' arguments as a JSON string.
    from hibana.api.chat_template import ChatTemplate
    from hibana.tokenizer import SnapshotTokenizer

    tok, tmpl = SnapshotTokenizer(snapshot), ChatTemplate(snapshot)

    def history(arguments):
        return {'max_tokens': 16, 'tools': [{'type': 'function', 'function': {
                    'name': 'get_weather', 'description': 'Weather for a city', 'parameters': TOOLS[0]['input_schema']}}],
                'messages': [{'role': 'user', 'content': 'Weather in Paris?'},
                             {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': {
                                 'name': 'get_weather', 'arguments': arguments}}]},
                             {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'sunny'}]}

    async def scenario():
        prompts, statuses = [], []
        for arguments in ({'city': 'Paris', 'days': 2}, '{"city": "Paris", "days": 2}', '{"city": '):
            engine = fake_engine('ok')
            async with httpx.AsyncClient(transport=httpx.ASGITransport(create_app(engine, tok, tmpl, {})), base_url='http://test') as client:
                response = await client.post('/v1/chat/completions', json=history(arguments))
            statuses.append(response.status_code)
            prompts.append(engine.submit.await_args.args[0] if response.status_code == 200 else None)
        return prompts, statuses

    prompts, statuses = asyncio.run(scenario())
    assert statuses == [200, 200, 400]
    assert prompts[0] == prompts[1]


@pytest.mark.parametrize('stream', [False, True])
def test_openai_developer_message_renders_like_system(snapshot, stream):
    from hibana.api.chat_template import ChatTemplate
    from hibana.tokenizer import SnapshotTokenizer

    tok, tmpl = SnapshotTokenizer(snapshot), ChatTemplate(snapshot)

    async def scenario():
        prompts, statuses = [], []
        for role in ('system', 'developer'):
            request = {'max_tokens': 16, 'stream': stream,
                       'tools': [{'type': 'function', 'function': {
                           'name': 'get_weather', 'description': 'Weather for a city', 'parameters': TOOLS[0]['input_schema']}}],
                       'messages': [{'role': role, 'content': 'Be brief.'},
                                    {'role': 'user', 'content': 'Weather in Paris?'}]}
            engine = fake_engine('ok')
            app = create_app(engine, tok, tmpl, {})
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app, raise_app_exceptions=False), base_url='http://test') as client:
                response = await client.post('/v1/chat/completions', json=request)
            statuses.append(response.status_code)
            prompts.append(engine.submit.await_args.args[0] if response.status_code == 200 else None)
        return prompts, statuses

    prompts, statuses = asyncio.run(scenario())
    assert statuses == [200, 200]
    assert prompts[0] == prompts[1]


@pytest.mark.parametrize('stream', [False, True])
def test_openai_developer_message_inside_conversation_renders_like_system(snapshot, stream):
    from hibana.api.chat_template import ChatTemplate
    from hibana.tokenizer import SnapshotTokenizer

    tok, tmpl = SnapshotTokenizer(snapshot), ChatTemplate(snapshot)

    async def scenario():
        prompts, statuses = [], []
        for role in ('system', 'developer'):
            request = {'max_tokens': 16, 'stream': stream,
                       'tools': [{'type': 'function', 'function': {
                           'name': 'get_weather', 'description': 'Weather for a city', 'parameters': TOOLS[0]['input_schema']}}],
                       'messages': [{'role': 'user', 'content': 'Weather in Paris?'},
                                    {'role': role, 'content': 'Be brief.'}]}
            engine = fake_engine('ok')
            app = create_app(engine, tok, tmpl, {})
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app, raise_app_exceptions=False), base_url='http://test') as client:
                response = await client.post('/v1/chat/completions', json=request)
            statuses.append(response.status_code)
            prompts.append(engine.submit.await_args.args[0] if response.status_code == 200 else None)
        return prompts, statuses

    prompts, statuses = asyncio.run(scenario())
    assert statuses == [200, 200]
    assert prompts[0] == prompts[1]


def test_claude_code_request_shape_renders(snapshot):
    # Claude Code 2.1.280: system blocks, a system message inside `messages`
    # after the first user turn, adaptive thinking, context_management and output_config.
    from hibana.api.chat_template import ChatTemplate
    from hibana.tokenizer import SnapshotTokenizer

    tok, tmpl = SnapshotTokenizer(snapshot), ChatTemplate(snapshot)
    request = {
        'model': 'claude-hibana-qwen3.8', 'max_tokens': 32000, 'stream': False,
        'thinking': {'type': 'adaptive', 'display': 'omitted'}, 'output_config': {'effort': 'high'},
        'context_management': {'edits': [{'type': 'clear_thinking_20251015', 'keep': 'all'}]},
        'metadata': {'user_id': '{}'}, 'tools': TOOLS,
        'system': [{'type': 'text', 'text': 'x-billing: v1;'},
                   {'type': 'text', 'text': 'You are an agent.', 'cache_control': {'type': 'ephemeral'}}],
        'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': '<system-reminder>ctx</system-reminder>'},
                                                  {'type': 'text', 'text': 'say hi'}]},
                     {'role': 'system', 'content': [{'type': 'text', 'text': '# Environment\ncwd: /repo'}]}]}

    async def scenario():
        engine = fake_engine('hi')
        async with httpx.AsyncClient(transport=httpx.ASGITransport(create_app(engine, tok, tmpl, {})), base_url='http://test') as client:
            response = await client.post('/v1/messages?beta=true', json=request)
        return response, engine.submit.await_args.args[0]

    response, ids = asyncio.run(scenario())
    assert response.status_code == 200, response.text
    text = tok.decode(ids, skip_special_tokens=False)
    assert text.count('<|im_start|>system') == 1
    assert '<|im_start|>user\n<system-reminder>\n# Environment\ncwd: /repo\n</system-reminder><|im_end|>' in text
    assert text.index('say hi') < text.index('# Environment')


def test_openai_leading_system_messages_merge(snapshot):
    from hibana.api.chat_template import ChatTemplate
    from hibana.tokenizer import SnapshotTokenizer

    tok, tmpl = SnapshotTokenizer(snapshot), ChatTemplate(snapshot)
    request = {'max_tokens': 8, 'messages': [{'role': 'system', 'content': 'first'}, {'role': 'system', 'content': 'second'},
                                             {'role': 'user', 'content': 'hi'}]}

    async def scenario():
        engine = fake_engine('ok')
        async with httpx.AsyncClient(transport=httpx.ASGITransport(create_app(engine, tok, tmpl, {})), base_url='http://test') as client:
            response = await client.post('/v1/chat/completions', json=request)
        return response, engine.submit.await_args.args[0]

    response, ids = asyncio.run(scenario())
    assert response.status_code == 200, response.text
    text = tok.decode(ids, skip_special_tokens=False)
    assert text.count('<|im_start|>system') == 1 and 'first\n\nsecond<|im_end|>' in text


@pytest.mark.parametrize('field,default,switch,expected', [
    ({'output_config': {'effort': 'low'}}, '', None, (True, 'low')),
    ({'output_config': {'effort': 'medium'}}, '', None, (True, 'medium')),
    ({'output_config': {'effort': 'high'}}, '', None, (True, 'xhigh')),
    ({'output_config': {'effort': 'max'}}, '', None, (True, 'xhigh')),
    ({'reasoning_effort': 'low'}, '', None, (True, 'low')),
    ({'reasoning_effort': 'minimal'}, '', None, (True, 'low')),
    ({'reasoning_effort': 'NONE'}, '', None, (False, None)),
    ({'output_config': {'effort': 'unheard-of'}}, '', None, (True, None)),
    ({'output_config': {'effort': 'low'}, 'chat_template_kwargs': {'reasoning_effort': 'medium'}}, '', None, (True, 'medium')),
    # the server's level stands in for a request that names none (an unknown one counts as none)
    ({}, '', None, (True, None)),
    ({}, 'none', None, (False, None)),
    ({}, 'low', None, (True, 'low')),
    ({'reasoning_effort': 'unheard-of'}, 'none', None, (False, None)),
    ({'reasoning_effort': 'high'}, 'none', None, (True, 'xhigh')),  # a request asking for reasoning gets it
    ({'reasoning_effort': 'none'}, 'high', None, (False, None)),
    # an explicit switch decides on or off, and a level reaches the template only with thinking on
    ({'chat_template_kwargs': {'enable_thinking': True}}, 'none', None, (True, None)),
    ({'chat_template_kwargs': {'enable_thinking': False}, 'reasoning_effort': 'high'}, '', None, (False, None)),
    ({'output_config': {'effort': 'high'}}, '', False, (False, None)),
    ({}, 'none', True, (True, None)),
    ({'chat_template_kwargs': {'enable_thinking': False}}, '', True, (True, None)),  # the Messages switch wins
])
def test_thinking_and_effort_resolve_from_the_request_then_the_server(field, default, switch, expected):
    from hibana.api.validation import _template_kwargs
    kwargs, thinking = _template_kwargs(field, default, switch)
    assert (thinking, kwargs.get('reasoning_effort')) == expected


def test_effort_reaches_the_rendered_prompt(snapshot):
    from hibana.api.chat_template import ChatTemplate
    from hibana.tokenizer import SnapshotTokenizer

    tok, tmpl = SnapshotTokenizer(snapshot), ChatTemplate(snapshot)

    async def scenario(extra):
        engine = fake_engine('ok')
        async with httpx.AsyncClient(transport=httpx.ASGITransport(create_app(engine, tok, tmpl, {})), base_url='http://test') as client:
            response = await client.post('/v1/messages', json=body(thinking={'type': 'adaptive'}, **extra))
        assert response.status_code == 200, response.text
        return tok.decode(engine.submit.await_args.args[0], skip_special_tokens=False)

    assert 'Reasoning effort is set to low.' in asyncio.run(scenario({'output_config': {'effort': 'low'}}))
    assert 'Reasoning effort is set to xhigh.' in asyncio.run(scenario({'output_config': {'effort': 'high'}}))


@pytest.mark.parametrize('stream', [False, True])
def test_tool_call_in_unclosed_thinking_is_a_tool_use(stream):
    """The model ends its turn inside thinking with a complete call in it; the client still gets the call."""
    output = '\nLet me check.\n\n' + CALL
    response, _, _ = post(body(stream=stream, tools=TOOLS, thinking={'type': 'enabled', 'budget_tokens': 1024}), output, chunk=2)
    if stream:
        events = sse_events(response.text)
        deltas = [e['delta'] for e in events if e['type'] == 'content_block_delta']
        assert ''.join(d.get('thinking', '') for d in deltas).strip() == 'Let me check.'
        assert json.loads(''.join(d.get('partial_json', '') for d in deltas)) == {'city': 'Paris', 'days': 2}
        assert events[-2]['delta']['stop_reason'] == 'tool_use'
    else:
        result = response.json()
        assert [b['type'] for b in result['content']] == ['thinking', 'tool_use'] and result['stop_reason'] == 'tool_use'
        assert result['content'][1]['input'] == {'city': 'Paris', 'days': 2}


@pytest.mark.parametrize('stream', [False, True])
def test_chat_tool_call_in_unclosed_reasoning_is_a_tool_call(stream):
    openai_tools = [{'type': 'function', 'function': {'name': t['name'], 'parameters': t['input_schema']}} for t in TOOLS]
    payload = {'model': 'hibana', 'stream': stream, 'tools': openai_tools, 'chat_template_kwargs': {'enable_thinking': True},
               'messages': [{'role': 'user', 'content': 'weather?'}]}
    response, _, _ = post(payload, '\nLet me check.\n\n' + CALL, path='/v1/chat/completions', chunk=2)
    if stream:
        chunks = [json.loads(line[len('data: '):]) for line in response.text.splitlines()
                  if line.startswith('data: ') and line != 'data: [DONE]']
        deltas = [c['choices'][0]['delta'] for c in chunks if c.get('choices')]
        args = ''.join(tc['function'].get('arguments') or '' for d in deltas for tc in d.get('tool_calls') or [])
        finish = [c['choices'][0]['finish_reason'] for c in chunks if c.get('choices') and c['choices'][0]['finish_reason']]
        assert json.loads(args) == {'city': 'Paris', 'days': 2} and finish == ['tool_calls']
        assert not ''.join(d.get('content') or '' for d in deltas).strip()
    else:
        choice = response.json()['choices'][0]
        assert choice['finish_reason'] == 'tool_calls' and not (choice['message']['content'] or '').strip()
        assert json.loads(choice['message']['tool_calls'][0]['function']['arguments']) == {'city': 'Paris', 'days': 2}
        assert choice['message']['reasoning_content'].strip() == 'Let me check.'
    from hibana.engine import config
    with config.using(config.current().replace(model_alias='qwen3-coder')):
        response, _, _ = post({'max_tokens': 5, 'messages': [{'role': 'user', 'content': 'hi'}]}, 'ok')
        assert response.json()['model'] == 'qwen3-coder'
        response, _, _ = post(body(model='claude-opus-4-1'), 'ok')
        assert response.json()['model'] == 'claude-opus-4-1'
