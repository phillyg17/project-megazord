"""Two fixed simple-domain tool-use controls, excluded from benchmark scores.

Uses the unchanged serial decoder and harness, keeping the original public
rollouts intact. Run with the Phase 4 MLX environment, outside the GPU sandbox.
"""
import argparse
import fcntl
import json
import os
import secrets
import subprocess
from http.server import HTTPServer
from pathlib import Path

import diagnose_prompts
import phase4_automation as ab

RAW = ab.ROOT / 'models/phase4/automation/tool-control-v2'
OUT = ab.ROOT / 'reports/phase4/prechecks/workflow-diagnosis'
TASKS = ['simple.sf_opp_closed_won', 'simple.email_sf_contact_phone_update']


class SchemaDecoder(ab.Decoder):
    """Change only the tool declaration sent to the renderer."""
    def reply(self, body):
        tools = diagnose_prompts.schema_control(body['tools'])
        return super().reply(dict(body, tools=tools))


def run(arm, variant):
    root = RAW / variant
    out = OUT / 'tool-control-v2' / variant
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    raw = root / f'{arm}.json'
    if raw.exists() or (root / f'{arm}-turns.jsonl').exists() or Path(str(raw)+'.ckpt').exists():
        raise FileExistsError(f'Diagnostic already started. Refusing to mix runs in {raw}')
    config = dict(diagnostic_only=True, variant=variant, arm=arm,
                  adapter_sha256=ab.sha(Path(diagnose_prompts.__file__).read_bytes()), tasks=TASKS, max_steps=50,
                  cap=ab.CAP, thinking=True, temperature=0, concurrent=1,
                  decoder_sha256=ab.sha(Path(ab.__file__).read_bytes()),
                  client_sha256=ab.sha(ab.CLIENT.read_bytes()),
                  template_sha256=ab.sha(ab.BOLT.read_bytes()),
                  source_sha256=ab.sha(Path(__file__).read_bytes()))
    ab.write(out / f'control-{arm}-config.json', config)
    decoder = SchemaDecoder(arm) if variant == 'schema' else ab.Decoder(arm)
    key = secrets.token_hex(16)
    with HTTPServer(('127.0.0.1', ab.PORT), ab.Handler) as server:
        server.key = key
        server.decoder = decoder
        server.events = root / f'{arm}-turns.jsonl'
        server.failed = False
        server.overflows = 0
        server.timeout = 1
        cmd = [str(ab.AB / '.venv/bin/python'), '-B', str(ab.CLIENT),
               '--model', arm, '--base-url', f'http://127.0.0.1:{ab.PORT}/v1',
               '--domains', 'simple', '--tasks', ','.join(TASKS), '--toolset', 'api',
               '--max-steps', '50', '--max-concurrent', '1',
               '--extra-body', json.dumps(dict(temperature=0, max_tokens=ab.CAP)),
               '--export-json', str(raw), '--save-every', '1', '--no-ensure-complete']
        env = {k: v for k, v in os.environ.items() if k in ('HOME', 'LANG', 'PATH', 'TMPDIR', 'USER')}
        env.update(OPENAI_API_KEY=key, PYTHON_DOTENV_DISABLED='1', HF_HUB_OFFLINE='1',
                   HF_DATASETS_OFFLINE='1', PYTHONUNBUFFERED='1',
                   NO_PROXY='127.0.0.1,localhost', DO_NOT_TRACK='1')
        with (root / f'{arm}-client.log').open('w') as log:
            proc = subprocess.Popen(cmd, cwd=ab.AB, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                while proc.poll() is None:
                    server.handle_request()
                    if server.failed:
                        raise RuntimeError('Control inference failed')
                if proc.returncode:
                    raise RuntimeError(f'Control client exited {proc.returncode}; see {log.name}')
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    data = json.loads(raw.read_text())
    assert {r['name'] for r in data['tasks']} == set(TASKS)
    events = [json.loads(line) for line in server.events.read_text().splitlines()]
    summary = dict(config=config, raw_sha256=ab.sha(raw.read_bytes()),
                   harness_issues=ab.automation_issues(data),
                   empty_events=sum(e['empty'] for e in events),
                   capped_events=sum(e['finish'] == 'length' for e in events),
                   rows=[dict(task=t['name'], partial_credit=t['score'], passed=t['passed'],
                              model_calls=t['num_model_calls'], tool_calls=t['num_tool_calls']) for t in data['tasks']])
    ab.write(out / f'control-{arm}.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    del server.decoder, decoder
    ab.mx.clear_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arms', nargs='+', choices=ab.ARMS)
    parser.add_argument('--variant', choices=('original', 'schema', 'paired'), default='original')
    args = parser.parse_args()
    variants = ('original', 'schema') if args.variant == 'paired' else (args.variant,)
    with (ab.ROOT / 'models/phase4/queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in args.arms:
            for variant in variants:
                run(arm, variant)
