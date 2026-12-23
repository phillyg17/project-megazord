"""Reconcile archived evidence for the Phase 4 decision. Never launches inference."""
import math
from pathlib import Path

import verify_gate
from gate_data import ROOT, sha
from phase4_queue import ARMS, AUTO_OUT, AUTO_RAW, OUT, RUN_ID, check, load, write
from score_eval import paired

PHASE4 = OUT.parent
DIAG = OUT / 'workflow-diagnosis'


def public_baselines():
    replay = load(DIAG / 'audit.json')
    prompts = load(DIAG / 'prompts.json')
    assert replay['run_id'] == prompts['run_id'] == RUN_ID
    result = {}
    reference = None
    for arm in ARMS:
        path = AUTO_RAW / f'{arm}.json'
        raw = load(path)
        summary = load(AUTO_OUT / f'automation-{arm}.json')
        audit = replay['arms'][arm]
        token_audit = prompts['arms'][arm]
        assert sha(path.read_bytes()) == summary['raw_sha256'] == audit['raw_sha256']
        assert token_audit['events_sha256'] == sha((AUTO_RAW / f'{arm}-turns.jsonl').read_bytes())
        assert token_audit['assistant_turns'] == token_audit['matched_prompts_with_two_blank_types']
        assert token_audit['extra_log_entries'] == 0
        rows = {r['name']:r for r in raw['tasks']}
        assert len(rows) == len(raw['tasks']) == audit['matching_scores'] == audit['matching_assertion_results'] == 30
        assert set(rows) == {r['task'] for r in audit['rows']}
        assert all(rows[r['task']]['score'] == r['replay_score'] for r in audit['rows'])
        assert all(r['passed'] == (r['score'] == 1) for r in rows.values())
        if reference is None:
            reference = set(rows)
        assert reference == set(rows)
        events = [load_event for load_event in token_audit['empty'] if load_event['finish']=='stop']
        assert len(events) == summary['empty_stops']
        execution = AUTO_OUT / f'automation-{arm}-execution.json'
        serial = len(load(execution)[0]['saved']) if execution.exists() else len(rows)
        try:
            check('automation', arm)
        except ValueError:
            assert summary['errors'] and summary['empty_stops']
            verified = False
        else:
            verified = True
        result[arm] = dict(verified=verified, tasks=len(rows), serial=serial, batched=len(rows)-serial,
                           replayed_scores=audit['matching_scores'], empty_stops=len(events),
                           length_empty=len(token_audit['empty'])-len(events),
                           partial_credit=sum(r['score'] for r in rows.values())/len(rows) if verified else None,
                           strict_passes=sum(r['passed'] for r in rows.values()) if verified else None,
                           raw_sha256=summary['raw_sha256'])
    return result


def prechecks():
    graphs = {}
    for arm, count in [('C0',11812864),('A1',11970560),('A2',11801600)]:
        check('graph',arm)
        report = load(OUT/f'graph-{arm}.json')
        assert report['arm']==arm and report['trainable']==count and report['tokens']==2048
        first, second = [s['max_abs_grad'] for s in report['steps']]
        assert first and first.keys()==second.keys() and any(k.endswith('.output') for k in first)
        assert all(math.isfinite(v) and (v>0 if k.endswith('.output') else v==0) for k,v in first.items())
        assert all(math.isfinite(v) and v>0 for v in second.values())
        graphs[arm] = dict(trainable=count, parity_and_gradients=True, disposable_steps=2)
    pilots = {}
    for teacher in ['cascade','muse']:
        check('pilot',teacher)
        r = load(OUT/f'pilot-{teacher}.json')['all']
        assert r['replayed']==r['accepted'] and r['translated']==r['calls']
        pilots[teacher] = dict(attempts=r['n'],replayed=r['replayed'])
    for arm in ARMS:
        check('context',arm)
    return graphs, pilots


def main():
    if not __debug__:
        raise RuntimeError('Verification requires Python assertions')
    verify_gate.main()
    a,b = [verify_gate.col(verify_gate.table(s,300),'it') for s in ('winner','matched_batches')]
    batch = paired(a,b)
    batch.update(original=sum(a.values()), regrouped=sum(b.values()), changed=batch['wins']+batch['losses'])
    graphs, pilots = prechecks()
    public = public_baselines()
    labels = load(OUT/'service-labels-v1/audit.json')
    schema = load(DIAG/'tool-control-v2/audit.json')
    assert labels['diagnostic_only'] and schema['diagnostic_only']
    flags = [a for a,r in public.items() if not r['verified']]
    # This is a review of the archived prechecks only. It cannot approve a
    # trained model, even if every historical export is clean.
    snapshot = dict(run_id=RUN_ID, source_sha256=sha(Path(__file__).read_bytes()),
        protocol_sha256=sha((ROOT/'protocols/phase3_arch_surgery.md').read_bytes()),
        public=public, failed_public_audits=flags, ifbench_batch_sensitivity=batch,
        human_eval_transfer=verify_gate.read('checks')['HumanEval']['paired'],
        graphs=graphs, pilots=pilots,
        diagnostic_pairs=dict(schema=len(schema['pairs']), labels=len(labels['comparisons']['pairs'])),
        dataset_manifest_present=(PHASE4/'dataset_manifest.json').is_file(),
        required_mbpp_net_wins=dict(vs_base=math.ceil(257*3/100),vs_lora=math.ceil(257*2/100)))
    write(PHASE4/'validation_evidence.json',snapshot)
    print('Historical export audit failures:',flags)
    print('Rebatching the same model:',batch)


if __name__ == '__main__':
    main()
