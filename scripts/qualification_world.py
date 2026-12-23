"""Serial AutomationBench client and replay, with process-local simulator fixtures."""
import copy
import json
import os
import random
import sys
import time
import uuid
from datetime import datetime, timezone
from unittest.mock import patch

if __name__ == '__main__' and os.environ.get('PYTHONHASHSEED') != '0':
    os.execve(sys.executable, [sys.executable, '-B', *sys.argv],
              dict(os.environ, PYTHONHASHSEED='0', AUTOMATIONBENCH_STRICT_ASSERTIONS='1'))

import pydantic
from gate_data import PROJECT, sha

AB = PROJECT / 'third_party/AutomationBench'
sys.path.insert(0, str(AB))
rng = random.Random()
moment = None


class ClockMeta(type):
    def __instancecheck__(cls, value):
        return isinstance(value, datetime)


class Clock(datetime, metaclass=ClockMeta):
    @classmethod
    def now(cls, tz=None):
        if moment is None:
            raise RuntimeError('Simulator clock not initialized')
        return moment.astimezone(tz) if tz else moment.replace(tzinfo=None)


class Proxy:
    def __init__(self, module, **overrides):
        self.module = module
        vars(self).update(overrides)

    def __getattr__(self, name):
        return getattr(self.module, name)


def uuid4():
    return uuid.UUID(int=rng.getrandbits(128), version=4)


# Some schema fields bind datetime.now at import, before a world exists.
field = pydantic.Field
def scenario_field(*args, **kwargs):
    if (kwargs.get('default_factory') == datetime.now and
            sys._getframe(1).f_globals['__name__'].startswith('automationbench.schema.')):
        kwargs['default_factory'] = Clock.now
    return field(*args, **kwargs)


with patch.object(pydantic, 'Field', scenario_field):
    import diagnose_workflows as wf
from automationbench.runner import AutomationBenchEnv


def reset(info):
    global moment
    state = wf.strip_none_values(info['initial_state'])
    moment = datetime.fromisoformat(state['meta']['current_time']).astimezone(timezone.utc)
    rng.seed('megazord-v1|' + digest(state))
    # Scope overrides to the simulator. HTTP authentication and SDK IDs stay random.
    overrides = dict(uuid=Proxy(uuid, uuid4=uuid4), uuid4=uuid4, random=rng,
                     datetime=Clock, time=Proxy(time, time=lambda: moment.timestamp()))
    for name, mod in list(sys.modules.items()):
        if mod and name.startswith(('automationbench.schema.', 'automationbench.tools.api.')):
            for key, value in overrides.items():
                if key in vars(mod) and (vars(mod)[key] is globals()[key] or
                        (key == 'uuid4' and vars(mod)[key] is uuid.uuid4)):
                    setattr(mod, key, value)


def digest(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))


def prepare(task):
    task = copy.deepcopy(task)
    info = task['info']
    info['initial_state'] = wf.strip_none_values(info['initial_state'])
    info['assertions'] = wf.strip_none_values(info['assertions'])
    reset(info)
    world = wf.WorldState(**info["initial_state"])
    wf.initialize_protected_rows(world, info["assertions"])
    world.meta.allowed_services = wf.compute_allowed_services(info["initial_state"], info["assertions"], info["zapier_tools"])
    return task, world


def fixture(task):
    task, world = prepare(task)
    return dict(prompt=digest(task['prompt']), info=digest(task['info']),
                world=digest(world.model_dump(mode='json')))


def replay(task, record):
    task, world = prepare(task)
    assert task['prompt'] == record['messages'][:2]
    replies = {m['tool_call_id']: m['content'] for m in record['messages'] if m['role']=='tool'}
    calls = 0
    for message in record['messages']:
        for raw in message.get('tool_calls') or []:
            call = wf.unpack(raw)
            args = wf.unpack(call['arguments'])
            try:
                observation = wf.invoke(world, call['name'], args)
            except TypeError as exc:
                if str(exc) != "api_fetch() missing 1 required positional argument: 'method'":
                    raise
                observation = str(exc)
            assert wf.unpack(observation) == wf.unpack(replies.pop(call['id'])), (record['name'], calls)
            calls += 1
    assert not replies and calls == record['num_tool_calls']
    state = dict(world=world, initial_state=copy.deepcopy(task['info']['initial_state']), info=task['info'])
    score = wf.partial_credit(state)
    assert record['end_state'] == world.model_dump(mode='json'), record['name']
    assert score == record['score'] and wf.task_completed_correctly(state) == record['passed']
    assert state['_assertion_results'] == record['assertion_results']
    return dict(partial=score, passed=record['passed'], assertions=record['assertion_results'])


async def inventory():
    from automationbench.scripts import eval as harness
    from verifiers.envs.environment import normalize_messages
    dataset = harness.get_combined_dataset(harness.DEFAULT_DOMAINS)
    env = AutomationBenchEnv(dataset=dataset, rubric=harness.create_rubric(), max_turns=50, toolset='api')
    tasks = wf.task_inventory()
    fixtures = {}
    for row in dataset:
        name = harness._task_name(row)
        expected = fixture(tasks[name])
        reset(json.loads(row['info']))
        row['prompt'] = normalize_messages(row['prompt'], field_name='input.prompt')
        verify(await env.setup_state(dict(row)), expected)
        fixtures[name] = expected
    assert len(dataset) == len(fixtures) == len(tasks) == 30
    return fixtures


def verify(result, expected):
    assert digest([m.model_dump(exclude_none=True) for m in result['prompt']]) == expected['prompt']
    assert digest(result['world'].model_dump(mode='json')) == expected['world']
    assert digest(dict(initial_state=result['initial_state'], assertions=result['info']['assertions'],
                       zapier_tools=result['info']['zapier_tools'])) == expected['info']


def client():
    from automation_local_client import harness
    from qualify_phase4 import MANIFEST, load
    fixtures = load(MANIFEST)['workflows']
    order = iter(fixtures)
    original = AutomationBenchEnv.setup_state

    async def setup(self, state, **kwargs):
        info = state['info']
        if isinstance(info, str):
            info = json.loads(info)
        reset(info)
        result = await original(self, state, **kwargs)
        expected = fixtures[next(order)]
        verify(result, expected)
        return result

    assert '--no-ensure-complete' in sys.argv and os.environ['PYTHONHASHSEED'] == '0'
    AutomationBenchEnv.setup_state = setup
    harness.main()


if __name__ == '__main__':
    client()
