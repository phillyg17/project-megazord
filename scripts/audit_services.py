"""Audit service visibility pairs offline in the pinned AutomationBench venv."""
import argparse
import copy
import re
import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from diagnose_prompts import BOLT, TOKENIZER, history
from diagnose_workflows import audit_task, unpack, TOOLS, api_fetch
from unittest.mock import patch
from diagnose_discovery import service
from phase4_queue import ARMS, AUTO_RAW, automation_issues, load, sha, write
from service_labels import ID, PLAN, MAP, RAW, REPORT, TASKS, VARIANTS, annotate, design, fixtures


def contains_source(result, source):
    if isinstance(result, list):
        return any(contains_source(item, source) for item in result)
    if not isinstance(result, dict):
        return False
    if (result.get('id') == source['id'] or result.get('message_id') == source['id']) and (
            result.get('body_plain') == source['body_plain']):
        return True
    return any(contains_source(item, source) for item in result.values())


def path_metrics(task, record, allowed):
    source, = task['info']['initial_state']['gmail']['messages']
    destination, = set(allowed)-{'gmail'}
    tools = {}
    read = False
    read_then_write = False
    counts = Counter()
    for message in record['messages']:
        for raw in message.get('tool_calls') or []:
            call = unpack(raw)
            # Parallel calls are chosen together. Only earlier turns count as evidence.
            tools[call['id']] = call['name'], unpack(call['arguments']), read
        if message['role'] != 'tool':
            continue
        name, args, prior_read = tools.pop(message['tool_call_id'])
        result = unpack(message['content'])
        if name == 'api_search':
            for hit in result['results']:
                assert 'connection_status' not in hit
                counts['hits'] += 1
                counts['disconnected_hits'] += service(hit['url']) not in allowed
        if name != 'api_fetch':
            continue
        counts['fetches'] += 1
        app = service(args['url'])
        if isinstance(result, dict) and result.get('error'):
            if isinstance(result['error'], dict) and result['error'].get('code') == 401:
                counts['disconnected'] += 1
                assert app and app not in allowed
            continue
        if app == 'gmail' and contains_source(result, source):
            read = True
        if app == destination and args.get('method','').upper() in ('PATCH','POST','PUT') and prior_read:
            read_then_write = True
    assert not tools
    return dict(source_read=read, read_then_pass=read_then_write and record['passed'],
                disconnected=counts['disconnected'], any_disconnected=counts['disconnected']>0,
                fetches=counts['fetches'], hits=counts['hits'], disconnected_hits=counts['disconnected_hits'])


def check_prompts(record, variant, routes, events, template, tools, tok):
    matched = []
    labelled = False
    for prefix, reply in history(record['messages']):
        annotated = annotate(prefix, routes)
        labelled |= annotated != prefix
        messages = annotated if variant=='labelled' else prefix
        text = template.render(messages=messages, tools=tools, bos_token='<bos>', enable_thinking=True,
                               conversational_mode=False, add_generation_prompt=True)
        digest = sha(json.dumps(tok.encode(text,add_special_tokens=False).ids))
        if not events[digest]:
            raise ValueError(f"Unmatched {record['name']} {variant} turn {len(matched)+1}")
        event = events[digest].popleft()
        assert event['calls']==len(reply.get('tool_calls') or [])
        assert event['empty']==(not (reply.get('content') or reply.get('tool_calls')))
        matched.append(event)
    assert len(matched)==record['num_model_calls']
    return dict(first_prompt=matched[0]['prompt_sha256'], first_response=matched[0]['request_id'],
                exposed=labelled, turns=len(matched), empty=sum(e['empty'] for e in matched),
                capped=sum(e['finish']=='length' for e in matched), unclosed=sum(e['unclosed'] for e in matched))


def replay_fetch(world, **arguments):
    # Verifiers returns argument binding failures as plain tool observations.
    # Narrow this to the observed missing-method error. Still compare the full
    # string to the export and never invent a method or execute a repaired call.
    try:
        return api_fetch(world=world, **arguments)
    except TypeError as exc:
        if 'method' in arguments or str(exc) != "api_fetch() missing 1 required positional argument: 'method'":
            raise
        return str(exc)


def restore_thread(task, record):
    """Pin only a missing source thread ID, using the message's fixed ID.
    A fresh random thread ID breaks replay of previously valid threads.get calls.
    """
    task = copy.deepcopy(task)
    source, = task['info']['initial_state']['gmail']['messages']
    saved, = [m for m in record['end_state']['gmail']['messages'] if m['id']==source['id']]
    generated = not source.get('thread_id')
    if generated:
        assert re.fullmatch('[0-9a-f]{16}', saved['thread_id'])
        source['thread_id'] = saved['thread_id']
    assert saved['thread_id']==source['thread_id']
    return task, generated


def verify(arm, variant, cases, routes, template, tools, tok):
    manifest = load(REPORT / f'{arm}.json')
    assert manifest['plan_sha256']==sha(PLAN.read_bytes()) and manifest['arm']==arm
    entry = manifest['variants'][variant]
    path = RAW / variant / f'{arm}.json'
    log = RAW / variant / f'{arm}-turns.jsonl'
    assert sha(path.read_bytes())==entry['raw_sha256'] and sha(log.read_bytes())==entry['events_sha256']
    data = load(path)
    meta = data['meta']
    assert meta['model']==arm and meta['domains']==['simple'] and meta['toolset']=='api'
    assert meta['max_steps']==50 and meta['benchmark_version'].startswith('1.5.')
    if entry['issues'] or automation_issues(data) or data['summary'].get('tasks_with_errors'):
        raise ValueError(f'Interrupted export for {arm}/{variant}')
    events = defaultdict(deque)
    for e in map(json.loads,log.read_text().splitlines()):
        events[e['prompt_sha256']].append(e)
    rows = {}
    for record in data['tasks']:
        name = record['name']
        task, generated = restore_thread(cases[name],record)
        with patch.dict(TOOLS, api_fetch=replay_fetch):
            replay = audit_task(task, record)
        assert replay['score_equal'] and replay['assertions_equal'] and not replay['end_stable_differences'], name
        assert all(c['observation_present'] and not c['stable_differences'] for c in replay['calls']), name
        assert record['passed']==(record['score']==1)
        metrics = path_metrics(task, record, replay['allowed_services'])
        assert metrics['disconnected']==sum(c['disconnected'] for c in replay['calls'])
        prompts = check_prompts(record,variant,routes,events,template,tools,tok)
        rows[name] = dict(**metrics, **prompts, generated_thread=generated, passed=record['passed'], credit=record['score'],
                          tool_calls=record['num_tool_calls'], terminal_issue=replay['final_call_issue'],
                          changed_services=replay['changed_services'])
    assert len(rows)==len(data['tasks'])==len(TASKS) and set(rows)==set(TASKS)
    assert not any(events.values())
    return rows


def summarize(rows):
    keys = ('passed','credit','disconnected','any_disconnected','fetches','source_read','read_then_pass',
            'hits','disconnected_hits','tool_calls','turns','empty','capped','unclosed','exposed')
    counts = {key:sum(r[key] for r in rows) for key in keys}
    counts['mean_credit'] = counts.pop('credit')/len(rows)
    return dict(n=len(rows), **counts)


def compare(runs):
    pairs = []
    for arm, run in runs.items():
        for task in TASKS:
            a,b = [run[v][task] for v in VARIANTS]
            if a['first_prompt']!=b['first_prompt'] or a['first_response']!=b['first_response']:
                raise ValueError(f'First turn not shared for {arm}/{task}')
            pairs.append(dict(arm=arm,task=task,original=a['passed'],labelled=b['passed'],
                              delta=int(b['passed'])-int(a['passed'])))
    changes = Counter(p['delta'] for p in pairs)
    return dict(wins=changes[1],losses=changes[-1],ties=changes[0],pairs=pairs)


def main(partial):
    cases, routes = fixtures()
    assert load(PLAN)==design(cases,routes) and load(MAP)==routes
    template = ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,
        extensions=['jinja2.ext.loopcontrols']).from_string(BOLT.read_text())
    tools = load(AUTO_RAW.parent/'diagnostic-turns.json')['tools']
    tok = Tokenizer.from_file(str(TOKENIZER))
    runs = {}
    for arm in ARMS:
        if partial and not (REPORT/f'{arm}.json').exists():
            continue
        runs[arm] = {}
        for variant in VARIANTS:
            rows = verify(arm,variant,cases,routes,template,tools,tok)
            runs[arm][variant] = rows
            print(arm,variant,summarize(list(rows.values())),flush=True)
    comparisons = compare(runs)
    if partial:
        return
    totals = {v:summarize([row for a in runs.values() for row in a[v].values()]) for v in VARIANTS}
    sensitivity = {v:summarize([row for a in runs.values() for row in a[v].values()
                               if not row['generated_thread']]) for v in VARIANTS}
    clean = [(a, task) for a in runs.values() for task in TASKS
             if all(not a[v][task]['empty'] for v in VARIANTS)]
    nonempty = {v:summarize([a[v][task] for a,task in clean]) for v in VARIANTS}
    flagged = sorted(f"{arm}/{v}/{task}" for arm in runs for v in VARIANTS for task in TASKS
                     if runs[arm][v][task]['empty'])
    print(totals,comparisons)
    write(REPORT/'audit.json',dict(run_id=ID, diagnostic_only=True, plan_sha256=sha(PLAN.read_bytes()),
          source_sha256=sha(Path(__file__).read_bytes()), totals=totals, fixed_threads=sensitivity, nonempty_pairs=nonempty,
          provisional=bool(flagged), empty_rollouts=flagged, comparisons=comparisons, runs=runs))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    main(parser.parse_args().partial)
