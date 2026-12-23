"""Audit completed AutomationBench workflows in disposable in-memory worlds.

Run with the pinned AutomationBench venv. No model calls, network, benchmark
reruns, training examples, or changes to the original exports.
"""
import copy
import importlib
import inspect
import json
import re
import sys
from collections import Counter
from pathlib import Path

from gate_data import ROOT, sha

AB = ROOT.parent / 'lfm3_long_context/third_party/AutomationBench'
RAW = ROOT / 'models/phase4/automation/bolt-thinking-v2'
OUT = ROOT / 'reports/phase4/prechecks/workflow-diagnosis'
sys.path.insert(0, str(AB))

from automationbench.runner import compute_allowed_services, strip_none_values
from automationbench.schema.world import WorldState
from automationbench.schema.clock import scenario_clock
from automationbench.tools.api import API_TOOLS, api_fetch, api_search
from automationbench.tools.api.impl.google_sheets import initialize_protected_rows
from automationbench.rubric import partial_credit, task_completed_correctly

TOOLS = {fn.__name__: fn for fn in API_TOOLS}


def task_inventory():
    tasks = {}
    for domain in ('sales', 'marketing', 'operations', 'support', 'finance', 'hr'):
        module = importlib.import_module(f'automationbench.domains.{domain}.tasks')
        for name, fn in inspect.getmembers(module, inspect.isfunction):
            if name.startswith('get_') and name.endswith('_task'):
                task = fn()
                tasks[task['task']] = task
    assert len(tasks) == 30
    return tasks


def new_world(task):
    info = task['info']
    world = WorldState(**copy.deepcopy(info['initial_state']))
    initialize_protected_rows(world, info['assertions'])
    world.meta.allowed_services = compute_allowed_services(
        info['initial_state'], info['assertions'], info['zapier_tools'])
    return world


def invoke(world, name, arguments):
    fn = TOOLS[name]
    with scenario_clock(world.meta.current_time):
        return fn(**arguments, **({'world': world} if 'world' in inspect.signature(fn).parameters else {}))


def unpack(value):
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return value


def stable_differences(original, replay, repeat, field='root'):
    """Count differing leaves that agree on two independent replays.

    Index/order, keys and types remain significant. Do not whitelist all IDs
    or timestamps, since many are fixed by the scenario.
    """
    if original == replay:
        return Counter()
    if type(original) is not type(replay) or type(replay) is not type(repeat):
        return Counter([field])
    if isinstance(replay, dict):
        if original.keys() != replay.keys() or replay.keys() != repeat.keys():
            return Counter([field])
        children = ((original[k], replay[k], repeat[k], k) for k in replay)
    elif isinstance(replay, list):
        if len(original) != len(replay) or len(replay) != len(repeat):
            return Counter([field])
        children = ((a, b, c, field) for a, b, c in zip(original, replay, repeat))
    else:
        return Counter([field]) if replay == repeat else Counter()
    result = Counter()
    for values in children:
        result.update(stable_differences(*values))
    return result


def final_call_issue(text, reason):
    if '<|tool_call>' not in text:
        return None
    if reason == 'length':
        return 'length'
    names = re.findall(r'<\|tool_call>call:([^{}]+)\{', text)
    if any(name not in TOOLS for name in names):
        return 'undeclared_name'
    stripped = re.sub(r'<\|"\|>.*?<\|"\|>', '', text, flags=re.S)
    if stripped.count('{') != stripped.count('}'):
        return 'unbalanced_braces'
    return 'other'


def audit_task(task, recorded):
    assert task['prompt'] == recorded['messages'][:2], 'Prompt drift'
    task = copy.deepcopy(task)
    info = task['info']
    info['initial_state'] = strip_none_values(info['initial_state'])
    info['assertions'] = [strip_none_values(a) for a in info['assertions']]
    world = new_world(task)
    repeat = new_world(task)
    initial = world.model_dump(mode='json')
    observations = {m['tool_call_id']: m['content'] for m in recorded['messages'] if m['role'] == 'tool'}
    rows = []
    for message in recorded['messages']:
        for encoded in message.get('tool_calls') or []:
            call = unpack(encoded)
            arguments = unpack(call['arguments'])
            result = unpack(invoke(world, call['name'], copy.deepcopy(arguments)))
            other = unpack(invoke(repeat, call['name'], copy.deepcopy(arguments)))
            expected = observations.get(call['id'])
            error = result.get('error') if isinstance(result, dict) else None
            if isinstance(error, dict) and error.get('code') == 401:
                service = re.fullmatch(r'No (\w+) account is connected to this workspace .*', error['message'])
                assert service and service[1] not in world.meta.allowed_services
            # Outputs may contain newly generated identifiers. Report any such
            # differences explicitly instead of normalizing away their effects.
            rows.append(dict(name=call['name'], observation_present=expected is not None,
                             observation_equal=expected is not None and result == unpack(expected),
                             stable_differences=stable_differences(unpack(expected), result, other),
                             error_code=str(error.get('code', 'message_only')) if isinstance(error, dict)
                             else ('message_only' if error else None),
                             disconnected=bool(isinstance(error, dict) and error.get('code') == 401),
                             error_message=error.get('message') if isinstance(error, dict) else error,
                             method=arguments.get('method'),
                             query=arguments.get('query') if call['name'] == 'api_search' else None))
    state = dict(world=world, initial_state=copy.deepcopy(task['info']['initial_state']), info=task['info'])
    score = partial_credit(state)
    end = world.model_dump(mode='json')
    unchanged = [service for service in end if end[service] == initial[service]]
    final = recorded['messages'][-1]
    assert len(rows) == len(observations) == recorded['num_tool_calls']
    return dict(task=recorded['name'], calls=rows,
                end_stable_differences=stable_differences(recorded['end_state'], end, repeat.model_dump(mode='json')),
                final_call_issue=final_call_issue(final.get('content') or '', recorded['stop_reasons'][-1]),
                allowed_services=world.meta.allowed_services,
                changed_services=[s for s in end if s not in unchanged],
                replay_end_state_equal=end == recorded['end_state'],
                replay_score=score, recorded_score=recorded['score'],
                score_equal=score == recorded['score'],
                assertions_equal=state['_assertion_results'] == recorded['assertion_results'],
                final_text=bool(final.get('content')), final_role=final['role'],
                malformed_final_tool='<|tool_call>' in (final.get('content') or ''),
                finish_reasons=recorded.get('finish_reasons'), stop_reasons=recorded.get('stop_reasons'))


def controls(tasks):
    """Read-only controls: show actual task data is reachable without credentials."""
    rows = []
    cases = [
        ('sales.zoom_stakeholder_mapping', 'gmail messages list',
         'https://gmail.googleapis.com/gmail/v1/users/me/messages', {}),
        ('sales.calendly_buffer_enforcement', 'calendly scheduled events',
         'https://api.calendly.com/scheduled_events', {}),
    ]
    for task_name, query, url, params in cases:
        world = new_world(tasks[task_name])
        search = json.loads(api_search(query, 5))
        result = json.loads(api_fetch(world, 'GET', url, params=params))
        assert not result.get('error'), result
        rows.append(dict(task=task_name, query=query,
                         search_ids=[r['id'] for r in search['results']],
                         url=url, successful=True, result_sha256=sha(json.dumps(result, sort_keys=True)),
                         result_keys=list(result), result_items={k: len(v) for k, v in result.items() if isinstance(v, list)}))
    return rows


def write_controls():
    """Exercise real catalog, read, write, and grading paths in two simple worlds."""
    from automationbench.domains.simple.tasks import (
        get_simple_email_sf_contact_phone_update, get_simple_sf_opp_closed_won)
    rows = []
    for factory in (get_simple_sf_opp_closed_won, get_simple_email_sf_contact_phone_update):
        task = factory()
        world = new_world(task)
        state = dict(world=world, initial_state=copy.deepcopy(task['info']['initial_state']), info=task['info'])
        before = partial_credit(state)
        assert before == 0 and not task_completed_correctly(state)

        def request(query, endpoint, *, path=None, params=None, body=None):
            catalog = unpack(invoke(world, 'api_search', dict(query=query, top_k=5)))
            entry, = [r for r in catalog['results'] if r['id'] == endpoint]
            url = entry['url'].format(**(path or {}))
            result = unpack(invoke(world, 'api_fetch', dict(method=entry['method'], url=url,
                                                            params=params, body=body)))
            assert isinstance(result, dict) and 'error' not in result, result
            return result

        if factory == get_simple_sf_opp_closed_won:
            request('salesforce update opportunity', 'salesforce.sobjects.opportunity.update',
                    path=dict(id='006001'), body=dict(StageName='Closed Won'))
        else:
            messages = request('gmail messages list', 'gmail.users.messages.list',
                               path=dict(userId='me'), params=dict(q='Jordan'))
            message = request('gmail messages get', 'gmail.users.messages.get',
                              path=dict(userId='me', id=messages['messages'][0]['id']))
            phone, = re.findall(r'\+[-0-9]+', message['body_plain'])
            contact = request('salesforce query', 'salesforce.query',
                              params=dict(q=f"SELECT Id,Phone FROM Contact WHERE Email = '{message['from']}'"))
            request('salesforce update contact', 'salesforce.sobjects.contact.update',
                    path=dict(id=contact['records'][0]['Id']), body=dict(Phone=phone))
        after = partial_credit(state)
        assert after == 1 and task_completed_correctly(state)
        rows.append(dict(task=task['task'], before=before, after=after, scripted=True))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = task_inventory()
    scripted = write_controls()
    arms = {}
    for arm in ('it', 'layers14_27', 'bolt'):
        path = RAW / f'{arm}.json'
        export = json.loads(path.read_text())
        assert len(export['tasks']) == len(tasks) and {t['name'] for t in export['tasks']} == set(tasks)
        assert sha(path.read_bytes()) == json.loads(
            (OUT.parent / RAW.name / f'automation-{arm}.json').read_text())['raw_sha256']
        rows = [audit_task(tasks[t['name']], t) for t in export['tasks']]
        calls = [c for r in rows for c in r['calls']]
        events = {e['request_id']: e for e in map(json.loads, (RAW / f'{arm}-turns.jsonl').read_text().splitlines())}
        arm_summary = dict(
            tasks=len(rows), tool_calls=len(calls),
            no_fetch=sum(not any(c['name']=='api_fetch' for c in r['calls']) for r in rows),
            no_write_method=sum(not any(c['method'] in ('POST','PUT','PATCH','DELETE') for c in r['calls']) for r in rows),
            terminal_call_issues=dict(Counter(r['final_call_issue'] for r in rows if r['final_call_issue'])),
            observations_with_stable_differences=sum(bool(c['stable_differences']) for c in calls),
            end_states_with_stable_differences=sum(bool(r['end_stable_differences']) for r in rows),
            call_names=dict(Counter(c['name'] for c in calls)),
            tool_error_codes=dict(Counter(c['error_code'] for c in calls if c['error_code'])),
            tasks_with_disconnected_calls=sum(any(c['disconnected'] for c in r['calls']) for r in rows),
            tasks_with_no_state_changes=sum(not r['changed_services'] for r in rows),
            calls_with_recorded_observation=sum(c['observation_present'] for c in calls),
            matching_observations=sum(c['observation_equal'] for c in calls),
            matching_end_states=sum(r['replay_end_state_equal'] for r in rows),
            matching_scores=sum(r['score_equal'] for r in rows),
            matching_assertion_results=sum(r['assertions_equal'] for r in rows),
            malformed_final_tool_texts=sum(r['malformed_final_tool'] for r in rows),
            empty_stop_events=[e for e in events.values() if e['empty'] and e['finish'] != 'length'],
            capped_events=sum(e['finish'] == 'length' for e in events.values()),
            unclosed_events=sum(e['unclosed'] for e in events.values()),
            observed_partial_credit=sum(r['recorded_score'] for r in rows) / len(rows),
            raw_sha256=sha(path.read_bytes()), rows=rows)
        arms[arm] = arm_summary
        print(arm, json.dumps({k: v for k, v in arm_summary.items() if k not in ('rows', 'empty_stop_events')}), flush=True)
    result = dict(run_id='bolt-thinking-v2', diagnostic_only=True,
                  source_sha256=sha(Path(__file__).read_bytes()), controls=controls(tasks), write_controls=scripted, arms=arms)
    (OUT / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Wrote', OUT / 'audit.json')


if __name__ == '__main__':
    main()
