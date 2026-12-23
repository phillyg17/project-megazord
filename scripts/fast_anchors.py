"""Batched local E4B-IT anchor generator + dev_lock, 100% compatible with stage1_generate.py lock."""
import json, re, sys, time
from pathlib import Path
from stage1_data import RAW, exclusion, checksum
from stage1_generate import dev_lock, sequence, scan
from phase4_queue import load, write, now
from qualify_phase4 import digest
from score_gate import final_answer
from run_eval import load as load_model, prompt as render_prompt, generate as batch_generate

TARGET = 500
BATCH = 24
CAP = 384

def main():
    t0 = time.monotonic()
    pool = load(RAW / 'pool.json')
    if not (RAW / 'dev.json').exists():
        print(now(), 'Running dev_lock...', flush=True)
        dev_lock(pool)
        print(now(), 'dev.json locked.', flush=True)

    b = (RAW / 'blocklist.bin').read_bytes()
    refs = dict.fromkeys((b[i:i+12] for i in range(0, len(b), 12)), 'locked reference')

    journal = RAW / 'attempts.jsonl'
    rows = [json.loads(s) for s in journal.read_text().splitlines()] if journal.exists() else []
    used = {r['id'] for r in rows}
    accepted = sum(1 for r in rows if r['accepted'] and r['teacher'] == 'it' and r['kind'] == 'anchor')
    print(now(), f'Existing anchors: {accepted}/{TARGET}', flush=True)
    if accepted >= TARGET:
        return

    ready = RAW / 'verified'
    ready.mkdir(exist_ok=True)
    candidates = [t for t in pool if t['split'] == 'train' and t['kind'] == 'anchor' and t['id'] not in used]
    m = load_model('it')
    idx = 0
    with journal.open('a', buffering=1) as log:
        while accepted < TARGET and idx < len(candidates):
            need = TARGET - accepted
            chunk_n = min(max(need + 16, BATCH), BATCH * 4, len(candidates) - idx)
            chunk = candidates[idx:idx + chunk_n]
            idx += chunk_n
            by_id = {t['id']: t for t in chunk}
            req_rows = [(t['id'], render_prompt(t['prompt'])) for t in chunk]
            results = {}
            for r in batch_generate(m, req_rows, CAP, BATCH):
                results[r['id']] = r
            for t in chunk:
                if accepted >= TARGET:
                    break
                k = t['id']
                r = results[k]
                row = dict(id=k, teacher='it', kind='anchor', accepted=False)
                try:
                    answer = final_answer(r['answer'], r['finish'])
                    if not answer.strip() or re.search(r'</?(think|analysis|reasoning)>', answer, re.I):
                        raise ValueError('No complete answer')
                    user = t['prompt']
                    scan([user, answer], refs)
                    messages = [dict(role='user', content=user), dict(role='assistant', content=answer)]
                    seq = sequence(messages, [])
                    obj = dict(id=k, origin=t['origin'], kind='anchor', teacher='it',
                               messages=messages, events=[], **seq)
                except ValueError as e:
                    row['reason'] = str(e)[:100]
                else:
                    path = ready / (digest(k) + '.json')
                    write(path, obj)
                    row.update(accepted=True, sha256=checksum(path),
                               tokens=len(obj['tokens']), targets=sum(obj['mask']))
                    accepted += 1
                used.add(k)
                log.write(json.dumps(row) + '\n')
            print(now(), f'it anchor {accepted}/{TARGET} verified ({time.monotonic()-t0:.1f}s)', flush=True)
    if accepted < TARGET:
        raise RuntimeError(f'Anchor pool exhausted at {accepted}/{TARGET}')
    print(now(), f'All {TARGET} E4B-IT anchors done in {time.monotonic()-t0:.1f}s', flush=True)

if __name__ == '__main__':
    main()
