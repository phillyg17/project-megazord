"""Read-only analysis of catalog visibility in the archived public rollouts.

Only reissue api_search, which is independent of the task world. Never issue a
fetch, change a model input, or give benchmark credit for a hypothetical action.
"""
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from diagnose_workflows import RAW, OUT, WorldState, api_search, unpack
from automationbench.tools.api.fetch import _router_service, _url_to_internal_path
from phase4_queue import ARMS, load, sha, write


def service(url):
    _, router = _url_to_internal_path(url)
    return _router_service(router) if router else None


@lru_cache(maxsize=None)
def wider_search(query):
    return json.loads(api_search(query, 50))['results']


def analyze(task, allowed):
    assert allowed == task['end_state']['meta']['allowed_services']
    counts = Counter(rollouts=1)
    by_id = {}
    offered = set()
    for msg in task['messages']:
        for encoded in msg.get('tool_calls') or []:
            call = unpack(encoded)
            name, args = call['name'], unpack(call['arguments'])
            # Take the snapshot before the turn's tool responses. A parallel
            # search cannot have influenced a fetch in the same assistant turn.
            by_id[call['id']] = name, args, offered.copy()
        if msg['role'] != 'tool':
            continue
        name, args, prior = by_id.pop(msg['tool_call_id'])
        result = unpack(msg['content'])
        if name == 'api_search':
            endpoints = result['results']
            services = [service(e['url']) for e in endpoints]
            assert all(s in WorldState.model_fields for s in services)
            counts['searches'] += 1
            counts['endpoints'] += len(services)
            counts['disconnected_endpoints'] += sum(s not in allowed for s in services)
            if not services:
                counts['empty_searches'] += 1
            elif services[0] not in allowed:
                counts['first_disconnected'] += 1
            offered.update(services)
            if not offered.intersection(allowed) and counts['searches'] == 1:
                counts['first_search_no_connected'] += 1
            if not set(services).intersection(allowed):
                counts['no_connected'] += 1
                wider = wider_search(args['query'])
                assert wider[:len(endpoints)] == endpoints
                if any(service(e['url']) in allowed for e in wider):
                    counts['connected_in_top_50_only'] += 1
        elif name == 'api_fetch':
            counts['fetches'] += 1
            err = result.get('error') if isinstance(result, dict) else None
            if isinstance(err, dict) and err.get('code') == 401:
                app = service(args['url'])
                assert app and app not in allowed
                counts['disconnected_fetches'] += 1
                counts['same_service_previously_shown'] += int(app in prior)
                counts['connected_alternative_previously_shown'] += bool(prior.intersection(allowed))
    assert not by_id
    if counts['searches'] and not offered.intersection(allowed):
        counts['never_offered_connected'] += 1
    if counts['disconnected_fetches']:
        counts['rollouts_with_401'] += 1
    return counts


def main():
    audit = load(OUT / 'audit.json')
    report = dict(diagnostic_only=True, run_id=RAW.name, source_sha256=sha(Path(__file__).read_bytes()), arms={})
    for arm in ARMS:
        path = RAW / f'{arm}.json'
        prior = audit['arms'][arm]
        assert sha(path.read_bytes()) == prior['raw_sha256']
        allowed = {r['task']: r['allowed_services'] for r in prior['rows']}
        rows = {t['name']: analyze(t, allowed[t['name']]) for t in load(path)['tasks']}
        sums = sum(rows.values(), Counter())
        assert len(rows) == 30 and sums['searches'] == prior['call_names']['api_search']
        assert sums['disconnected_fetches'] == prior['tool_error_codes']['401']
        assert sums['fetches'] == prior['call_names']['api_fetch']
        report['arms'][arm] = dict(raw_sha256=prior['raw_sha256'], totals=sums, rows=rows)
        print(arm, sums)
    write(OUT / 'discovery.json', report)


if __name__ == '__main__':
    main()
