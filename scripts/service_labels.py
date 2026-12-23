"""Frozen design and prompt-only treatment for the connected-service study."""
import copy
import json
from pathlib import Path

from phase4_queue import AUTO_RAW, OUT, ROOT, sha, write, load

ID = 'service-labels-v1'
RAW = AUTO_RAW.parent / ID
REPORT = OUT / ID
PLAN = REPORT / 'plan.json'
MAP = RAW / 'routes.json'
VARIANTS = ('original', 'labelled')
TASKS = ['simple.' + name for name in (
    'email_sf_contact_title_update', 'email_hs_create_contact', 'mailchimp_email_request',
    'gcal_product_review_from_email', 'email_airtable_lead', 'sheets_log_email_inquiry')]


def annotate(messages, routes):
    """Add a status to each api_search hit. Preserve all other input bytes."""
    user, = [m['content'] for m in messages if m['role']=='user']
    apps = routes['by_prompt'][sha(user)]
    result = []
    searches = set()
    for m in messages:
        for call in m.get('tool_calls') or []:
            if call['function']['name'] == 'api_search':
                searches.add(call['id'])
        if m['role']=='tool' and m['tool_call_id'] in searches:
            data = json.loads(m['content'])
            assert json.dumps(data, separators=(',', ':')) == m['content']
            for hit in data['results']:
                app = routes['services'][hit['url']]
                assert 'connection_status' not in hit
                hit['connection_status'] = 'connected' if app in apps else 'disconnected'
            m = dict(m, content=json.dumps(data, separators=(',', ':')))
        result.append(m)
    return result


def fixtures():
    from diagnose_workflows import new_world, partial_credit
    from diagnose_discovery import service, WorldState
    from automationbench.domains.simple import tasks
    from automationbench.tools.api.search import _load_schemas, _compute_url
    cases = {}
    by_prompt = {}
    services = {}
    for name in TASKS:
        task = getattr(tasks, 'get_' + name.replace('.', '_'))()
        assert task['task'] == name
        world = new_world(task)
        info = task['info']
        assert partial_credit(dict(world=world, initial_state=copy.deepcopy(info['initial_state']), info=info)) == 0
        apps = world.meta.allowed_services
        assert 'gmail' in apps and len(apps)==2 and len(info['assertions'])==1
        by_prompt[sha(task['prompt'][-1]['content'])] = apps
        cases[name] = task
    assert len(by_prompt) == len(TASKS)
    for api, schema in _load_schemas().items():
        for e in schema['endpoints']:
            url = _compute_url(api, schema.get('baseUrl',''), e.get('path',''))
            app = service(url)
            assert app in WorldState.model_fields
            services[url] = app
    return cases, dict(services=services, by_prompt=by_prompt)


def design(cases, routes):
    def hashed(obj):
        return sha(json.dumps(obj, sort_keys=True))
    return dict(run_id=ID, diagnostic_only=True, tasks=TASKS, variants=list(VARIANTS),
                arms=['it','layers14_27','bolt'], max_steps=50, cap=2048, temperature=0,
                thinking=True, toolset='api', concurrent_per_variant=len(TASKS), window=65536,
                engine='shared MLX batch, identical prompts deduplicated',
                difference='Append connection_status to each api_search hit at render time',
                primary='Paired change in strict task completion by model and task',
                secondary=['mean partial credit','401 fetches','tasks with 401','successful Gmail message reads',
                           'strict completion with successful source message read before destination write',
                           'tool calls','empty and capped turns'],
                tasks_sha256=hashed(cases), routes_sha256=hashed(routes),
                sources={f:sha((ROOT/'scripts'/f).read_bytes()) for f in (
                    'service_labels.py','phase4_services.py','phase4_automation.py','phase4_batched.py',
                    'automation_local_client.py')},
                template_sha256=sha((ROOT/'models/bolt/chat_template.jinja').read_bytes()))


if __name__ == '__main__':
    from diagnose_workflows import api_search
    cases, routes = fixtures()
    for t in cases.values():
        result = api_search('gmail messages list', 5)
        messages = t['prompt'] + [dict(role='assistant',tool_calls=[dict(id='a',function=dict(name='api_search'))]),
                                  dict(role='tool', tool_call_id='a', content=result)]
        rendered = annotate(messages, routes)
        assert 'connected' in rendered[-1]['content'] and messages[-1]['content']==result
    plan = design(cases, routes)
    for path, data in [(MAP,routes),(PLAN,plan)]:
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            assert load(path)==data
        else:
            write(path,data)
    print('Design verified',PLAN)
