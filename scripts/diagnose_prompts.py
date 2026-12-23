"""Reconstruct v2 input tokens on CPU and audit the tool schema, without inference."""
import copy
import json
import importlib.util
import sys
from collections import Counter, defaultdict
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from phase4_queue import ROOT, ARMS, AUTO_RAW, OUT, RUN_ID, load, sha, write

BOLT = ROOT / 'models/bolt/chat_template.jinja'
TOKENIZER = ROOT / 'models/it/tokenizer.json'
EMPTY_TYPE = 'type:<|"|><|"|>'
DEST = OUT / 'workflow-diagnosis'


def schema_control(tools):
    """Adapt only the pinned api_fetch unions for the single-type Bolt macro."""
    result = copy.deepcopy(tools)
    fetch, = [t['function'] for t in result if t['function']['name'] == 'api_fetch']
    props = fetch['parameters']['properties']
    for key, types in [('params', ['object', 'null']), ('body', ['object', 'array', 'null'])]:
        field = props[key]
        if field.pop('anyOf', None) != [{'type': t} for t in types]:
            raise ValueError(f'Unexpected api_fetch.{key} schema')
        # The original body description explicitly allows arrays. Keep it intact.
        field.update(type='object', nullable=True, properties={})
    return result


def history(messages):
    """Yield the actual chat prefix for each response, including parallel tools."""
    prefix = []
    for msg in messages:
        item = dict(role=msg['role'], content=msg.get('content') or '')
        if msg['role'] == 'assistant':
            yield prefix, msg
            if msg.get('tool_calls'):
                item['tool_calls'] = []
                for raw in msg['tool_calls']:
                    call = json.loads(raw)
                    fn = dict(name=call['name'], arguments=json.loads(call['arguments']))
                    item['tool_calls'].append(dict(id=call['id'], type='function', function=fn))
        if msg['role'] == 'tool':
            item['tool_call_id'] = msg['tool_call_id']
        prefix.append(item)


def load_parser():
    # Importing the top-level mlx_lm package initializes Metal. The parser is pure Python.
    paths = [Path(p) / 'mlx_lm/tool_parsers/gemma4.py' for p in sys.path]
    path = next(p for p in paths if p.is_file())
    spec = importlib.util.spec_from_file_location('gemma4_tool_parser', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.parse_tool_call, sha(path.read_bytes())


def main():
    parse, parser_digest = load_parser()
    tools = load(AUTO_RAW.parent / 'diagnostic-turns.json')['tools']
    adapted = schema_control(tools)
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
        extensions=['jinja2.ext.loopcontrols']).from_string(BOLT.read_text())
    tokenizer = Tokenizer.from_file(str(TOKENIZER))

    def render(prefix, definitions):
        return template.render(messages=prefix, tools=definitions, bos_token='<bos>',
            enable_thinking=True, conversational_mode=False, add_generation_prompt=True)

    report = dict(run_id=RUN_ID, parser_sha256=parser_digest, diagnostic_only=True, source_sha256=sha(Path(__file__).read_bytes()),
                  template_sha256=sha(BOLT.read_bytes()), tokenizer_sha256=sha(TOKENIZER.read_bytes()),
                  tools_sha256=sha(json.dumps(tools, sort_keys=True)), arms={})
    for arm in ARMS:
        assert load(AUTO_RAW / f'{arm}-config.json')['template'] == report['template_sha256']
        events = defaultdict(list)
        path = AUTO_RAW / f'{arm}-turns.jsonl'
        for event in map(json.loads, path.read_text().splitlines()):
            events[event['prompt_sha256']].append(event)
        export = load(AUTO_RAW / f'{arm}.json')
        counts = Counter()
        empty = []
        for task in export['tasks']:
            for i, (prefix, msg) in enumerate(history(task['messages'])):
                text = render(prefix, tools)
                assert text.partition('<turn|>')[0].count(EMPTY_TYPE) == 2
                if not i:
                    alternative = render(prefix, adapted)
                    assert EMPTY_TYPE not in alternative and alternative.count('nullable:true') == 2
                    counts['control_first_turns_without_blank_types'] += 1
                digest = sha(json.dumps(tokenizer.encode(text, add_special_tokens=False).ids))
                counts['assistant_turns'] += 1
                if not events.get(digest):
                    raise ValueError(f"Unmatched prompt {arm} {task['name']} turn {i+1}")
                event = events[digest].pop(0)
                assert event['calls'] == len(msg.get('tool_calls') or [])
                assert event['empty'] == (not (msg.get('tool_calls') or msg.get('content')))
                counts['matched_prompts_with_two_blank_types'] += 1
                # Round-trip the stored function and arguments, independent of
                # the original generation, whose raw tokens were not retained.
                for raw in msg.get('tool_calls') or []:
                    call = json.loads(raw)
                    fn = dict(name=call['name'], arguments=json.loads(call['arguments']))
                    assistant = dict(role='assistant', content='', tool_calls=[
                        dict(id=call['id'], type='function', function=fn)])
                    rendered = render([dict(role='user', content='Test'), assistant], tools)
                    payload = rendered.split('<|tool_call>')[-1].split('<tool_call|>')[0]
                    assert parse(payload) == fn
                    counts['stored_calls_round_tripped'] += 1
                if event['empty']:
                    empty.append(dict(task=task['name'], turn=i+1, finish=event['finish'],
                                      stop_id=event['stop_id'], reasoning_tokens=event['reasoning_tokens'],
                                      unclosed=event['unclosed']))
        counts['extra_log_entries'] = sum(map(len, events.values()))
        report['arms'][arm] = dict(counts, empty=empty, events_sha256=sha(path.read_bytes()))
        print(arm, counts)
    DEST.mkdir(parents=True, exist_ok=True)
    write(DEST / 'prompts.json', report)


if __name__ == '__main__':
    main()
