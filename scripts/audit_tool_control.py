"""Verify the paired Metal controls using the AutomationBench environment, offline."""
import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from diagnose_prompts import BOLT, TOKENIZER, EMPTY_TYPE, history, schema_control
from diagnose_workflows import audit_task
from diagnose_discovery import analyze
from automationbench.domains.simple.tasks import (
    get_simple_sf_opp_closed_won, get_simple_email_sf_contact_phone_update)
from phase4_queue import ARMS, AUTO_RAW, OUT, ROOT, automation_issues, load, sha, write

ID = 'tool-control-v2'
RAW = AUTO_RAW.parent / ID
REPORT = OUT / 'workflow-diagnosis' / ID
TASKS = {t['task']: t for t in (
    get_simple_sf_opp_closed_won(), get_simple_email_sf_contact_phone_update())}
VARIANTS = ('original', 'schema')


def digest(path):
    return sha(path.read_bytes())


def verify_config(arm, variant, config):
    scripts = ROOT / 'scripts'
    expected = dict(arm=arm, variant=variant, tasks=list(TASKS), diagnostic_only=True,
                    thinking=True, cap=2048, concurrent=1, temperature=0, max_steps=50,
                    adapter_sha256=digest(scripts / 'diagnose_prompts.py'),
                    decoder_sha256=digest(scripts / 'phase4_automation.py'),
                    client_sha256=digest(scripts / 'automation_local_client.py'),
                    source_sha256=digest(scripts / 'phase4_tool_control.py'),
                    template_sha256=digest(BOLT))
    if expected != config:
        raise ValueError(f'Configuration or source drift in {arm}/{variant}')


def check_target(task, recorded):
    rule, = task['info']['assertions']
    assert rule['type'] == 'salesforce_field_equals'
    def value(world):
        records = world['salesforce'][rule['collection']]
        record, = [r for r in records if r['id'] == rule['record_id']]
        return record[rule['field']]
    before = value(task['info']['initial_state'])
    after = value(recorded['end_state'])
    assert before != rule['value']
    if (after == rule['value']) != recorded['passed']:
        raise ValueError('Exported target field and strict grade disagree')
    return dict(target_field=rule['field'], target_changed=before != after, target_correct=after == rule['value'])


def verify_run(arm, variant, tok, template, tools):
    folder = REPORT / variant
    summary = load(folder / f'control-{arm}.json')
    verify_config(arm, variant, summary['config'])
    assert summary['config'] == load(folder / f'control-{arm}-config.json')
    raw = RAW / variant / f'{arm}.json'
    assert digest(raw) == summary['raw_sha256']
    data = load(raw)
    meta = data['meta']
    assert meta['model'] == arm and meta['domains'] == ['simple'] and meta['toolset'] == 'api'
    assert meta['max_steps'] == 50 and meta['benchmark_version'].startswith('1.5.')
    if automation_issues(data) or summary['harness_issues'] or data['summary'].get('tasks_with_errors'):
        raise ValueError(f'Interrupted harness export for {arm}/{variant}')
    assert len(data['tasks']) == len(TASKS) and {t['name'] for t in data['tasks']} == set(TASKS)
    log = RAW / variant / f'{arm}-turns.jsonl'
    events = defaultdict(deque)
    for event in map(json.loads, log.read_text().splitlines()):
        events[event['prompt_sha256']].append(event)
    rows = {}
    for t in data['tasks']:
        name = t['name']
        task = TASKS[name]
        checks = audit_task(task, t)
        assert checks['assertions_equal'] and checks['score_equal'] and not checks['end_stable_differences']
        assert all(c['observation_present'] and not c['stable_differences'] for c in checks['calls'])
        matched = []
        for prefix, msg in history(t['messages']):
            text = template.render(messages=prefix, tools=tools, bos_token='<bos>', enable_thinking=True,
                                   conversational_mode=False, add_generation_prompt=True)
            header = text.partition('<turn|>')[0]
            assert header.count(EMPTY_TYPE) == (2 if variant == 'original' else 0)
            assert header.count('nullable:true') == (2 if variant == 'schema' else 0)
            ids = tok.encode(text, add_special_tokens=False).ids
            key = sha(json.dumps(ids))
            if not events[key]:
                raise ValueError(f'Prompt mismatch in {arm}/{variant}/{name} turn {len(matched)+1}')
            event = events[key].popleft()
            assert event['calls'] == len(msg.get('tool_calls') or [])
            assert event['empty'] == (not (msg.get('content') or msg.get('tool_calls')))
            matched.append(event)
        assert len(matched) == t['num_model_calls']
        calls = checks['calls']
        visibility = analyze(t, checks['allowed_services'])
        rows[name] = dict(**check_target(task, t), passed=t['passed'], score=t['score'],
                          discovery=dict(visibility),
                          first_prompt_sha256=matched[0]['prompt_sha256'], turns=len(matched),
                          tool_calls=len(calls), tools=dict(Counter(c['name'] for c in calls)),
                          fetch_methods=dict(Counter(c['method'] for c in calls if c['method'])),
                          tool_errors=dict(Counter(c['error_code'] for c in calls if c['error_code'])),
                          changed_services=checks['changed_services'], terminal_issue=checks['final_call_issue'],
                          empty=sum(e['empty'] for e in matched), capped=sum(e['finish']=='length' for e in matched),
                          unclosed=sum(e['unclosed'] for e in matched))
    assert not any(events.values())
    assert summary['empty_events'] == sum(r['empty'] for r in rows.values())
    assert summary['capped_events'] == sum(r['capped'] for r in rows.values())
    assert summary['rows'] == [dict(task=k, partial_credit=r['score'], passed=r['passed'],
                                    model_calls=r['turns'], tool_calls=r['tool_calls']) for k,r in rows.items()]
    return dict(raw_sha256=digest(raw), events_sha256=digest(log), version=meta['benchmark_version'], rows=rows)


def compare(runs):
    pairs = []
    for arm in ARMS:
        for task in TASKS:
            a, b = [runs[arm][variant]['rows'][task] for variant in VARIANTS]
            if a['first_prompt_sha256'] == b['first_prompt_sha256']:
                raise ValueError('Control did not change the initial prompt')
            pairs.append(dict(arm=arm, task=task, original=a['passed'], schema=b['passed'],
                              change=int(b['passed'])-int(a['passed'])))
    return pairs


def main(partial):
    tools = load(AUTO_RAW.parent / 'diagnostic-turns.json')['tools']
    definitions = dict(original=tools, schema=schema_control(tools))
    tok = Tokenizer.from_file(str(TOKENIZER))
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
        extensions=['jinja2.ext.loopcontrols']).from_string(BOLT.read_text())
    runs = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for variant in VARIANTS:
            if partial and not (REPORT / variant / f'control-{arm}.json').exists():
                continue
            run = verify_run(arm, variant, tok, template, definitions[variant])
            runs[arm][variant] = run
            print(arm, variant, json.dumps(run['rows']), flush=True)
    if partial:
        return
    assert len({run['version'] for variants in runs.values() for run in variants.values()}) == 1
    for variant in VARIANTS:
        for task in TASKS:
            assert len({runs[a][variant]['rows'][task]['first_prompt_sha256'] for a in ARMS}) == 1
    result = dict(run_id=ID, diagnostic_only=True, source_sha256=digest(Path(__file__)),
                  tokenizer_sha256=digest(TOKENIZER), pairs=compare(runs), runs=runs,
                  replay_sha256=digest(ROOT/'scripts/diagnose_workflows.py'),
                  discovery_sha256=digest(ROOT/'scripts/diagnose_discovery.py'))
    write(REPORT / 'audit.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial', action='store_true', help='verify available exports without writing a result')
    main(parser.parse_args().partial)
