"""Render live progress and paired summaries from verified Phase 4 artifacts."""
import argparse, json, time
from pathlib import Path
from phase4_queue import OUT, GRAPH, ARMS, TEACHERS, load, check, now, RUNTIME, automation_issues, write
from phase4_queue import AUTO_RAW,AUTO_OUT,RUN_ID

def read_lines(p):
    if not p.exists():return []
    lines=p.read_text().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith('\n')]

def failed_automation_progress(export, audit):
    """Completion coverage remains separate from whether an arm passed audit."""
    count=len({r['name'] for r in export['tasks']})
    issues=set(automation_issues(export))|set(audit.get('interrupted_tasks',[]))
    details=['audit failed']
    if issues:details.append(f'{len(issues)} interrupted')
    empty=audit.get('empty_stops',0)
    if empty:details.append(f'{empty} empty stop'+('s' if empty!=1 else ''))
    return f"{count}/30 ({', '.join(details)})"

def render():
    state=load(OUT/'queue.json')
    incomplete={}
    for arm in ARMS:
        job=state['automation-'+arm]
        raw=AUTO_RAW/f'{arm}.json'
        if job['status'] in ('verified','failed') and raw.exists():
            export=load(raw)
            issues=set(automation_issues(export))
            summary=AUTO_OUT/f'automation-{arm}.json'
            if summary.exists():
                issues.update(load(summary)['interrupted_tasks'])
            if issues:
                job.update(status='failed',interrupted_tasks=sorted(issues))
                incomplete[arm]=(len(export['tasks'])-len(issues),len(issues))
    write(OUT/'audited_queue.json',state)
    statuses={job:r['status'] for job,r in state.items()}
    completed=sum(v=='verified' for v in statuses.values())
    active=', '.join(job for job,val in statuses.items() if val=='running')
    failed=', '.join(job for job,val in statuses.items() if val=='failed')
    table=['# Phase 4 · Precheck results','',f"**{completed}/{len(state)} jobs verified.**"]
    if active:table.append(f"Currently running \`{active}\`.")
    if failed:table.append(f"Review required for {failed}.")
    table+=['',f"Snapshot taken {now()}. [Protocol and scope](README.md) · [Job ledger](prechecks/audited_queue.json)",
            '','## Retrieval','',
            'Each cell counts exact answers across three individual lookups and one ordered three-code query. The four prompts share a document.',
            '','| Total budget | Gemma-IT | Layers 14–27 | Bolt |','|---:|---:|---:|---:|']
    for n in [8192,65536,98304,131072]:
        line=[f'{n:,}']
        reference=None
        for arm in ARMS:
            path=OUT/'context'/f'{arm}-{n}.json'
            if arm=='bolt' and n>65536:line.append('Outside limit')
            elif not path.exists():line.append('Pending')
            else:
                j=load(path)
                assert j['arm']==arm and j['budget']==n and len(j['items'])==4
                pairs=[(r['sha256'],r['expected']) for r in j['items']]
                if reference is None:reference=pairs
                assert pairs==reference
                hits=0
                for item in j['items']:
                    correct=item['answer'].strip()==' '.join(item['expected'])
                    assert correct==item['exact']
                    hits+=int(correct)
                line.append(f'[{hits}/4](prechecks/context/{path.name})')
        table.append('| '+' | '.join(line)+' |')
    table+=['','## Frozen-backbone checks','','| Arm | Trainable | Prefill Δ | Cached Δ | Steps 1 and 2 | MLX peak GB | Seconds per step |',
            '|---|---:|---:|---:|---|---:|---:|']
    for arm in GRAPH:
        status=statuses['graph-'+arm]
        if status!='verified':
            table.append(f'| {arm} | — | — | — | {status} | — | — |')
            continue
        check('graph',arm)
        j=load(OUT/f'graph-{arm}.json')
        a,b=j['steps']
        assert all(v>0 for k,v in a['max_abs_grad'].items() if k.endswith('.output'))
        assert all(v>0 for v in b['max_abs_grad'].values())
        peak=max(a['peak_mlx_GB'],b['peak_mlx_GB'])
        table.append(f"| [{arm}](prechecks/graph-{arm}.json) | {j['trainable']:,} | 0 | 0 | Passed | {peak:.2f} | {a['seconds']:.2f}, {b['seconds']:.2f} |")
    table+=['','## Teacher pilot','','Only finished runs receive yield estimates. Successful replays are excluded from training.',
            '','| Teacher | Tasks | Verified repairs | Repairs/hour | Retry rate | Translated calls | Replays / passing edits | Peak server RSS GB |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in TEACHERS:
        rows=read_lines(OUT/f'pilot-{name}.jsonl')
        if statuses['pilot-'+name]!='verified':
            table.append(f'| {name} | {len(rows)}/50 | — | — | — | — | — | — |')
            continue
        check('pilot',name)
        for effort,s in load(OUT/f'pilot-{name}.json').items():
            if effort=='thinking':continue
            table.append(f"| [{name} {effort}](prechecks/pilot-{name}.json) | {s['n']} | {s['accepted']} | {s['accepted_per_hour']:.2f} | {s['retry_fraction']:.1%} | {s['translated']}/{s['calls']} | {s['replayed']}/{s['patched']} | {s['peak_server_rss_GB']:.2f} |")
    table+=['','## AutomationBench Public 1.5','',f'Run `{RUN_ID}` uses the Bolt template with thinking enabled. Scores require all 30 public tasks per arm and a clean harness export.',
            '','| Arm | Tasks | Mean partial credit | Strict completions |','|---|---:|---:|---:|']
    for arm in ARMS:
        if arm in incomplete:
            count,aborted=incomplete[arm]
            table.append(f'| {arm} | {count}/30 ({aborted} interrupted) | — | — |')
            continue
        if statuses['automation-'+arm]!='verified':
            raw=AUTO_RAW/f'{arm}.json'
            audit=AUTO_OUT/f'automation-{arm}.json'
            if statuses['automation-'+arm]=='failed' and raw.exists():
                progress=failed_automation_progress(load(raw),load(audit) if audit.exists() else {})
                table.append(f'| {arm} | {progress} | — | — |')
                continue
            path=AUTO_RAW/f'{arm}.json.ckpt/results.jsonl'
            rows=read_lines(path)
            count=len({r.get('example_id') for r in rows if not r.get('error') and r.get('is_completed')})
            errors=sum(bool(r.get('error')) for r in rows)
            status=statuses['automation-'+arm]
            if errors:status+=f', {errors} interrupted'
            table.append(f'| {arm} | {count}/30 ({status}) | — | — |')
            continue
        check('automation',arm)
        data=load(AUTO_OUT/f'automation-{arm}.json')
        assert all(r['task_completed_correctly']==(r['partial_credit']==1) for r in data['items'])
        table.append(f"| [{arm}](prechecks/{RUN_ID}/automation-{arm}.json) | 30/30 | {data['partial_credit']:.2%} | {data['strict_count']}/30 |")
    if (OUT.parent/'workflow_diagnosis.md').exists() and RUN_ID=='bolt-thinking-v2':
        table+=['','[Workflow diagnosis and paired control](workflow_diagnosis.md)']
    if (OUT.parent/'service_labels.md').exists():
        table+=['','[Connected-service experiment](service_labels.md)']
    path=OUT.parent/'results.md'
    tmp=path.with_suffix('.part')
    tmp.write_text('\n'.join(table)+'\n')
    tmp.replace(path)
    return not active and all(v in ('verified','failed') for v in statuses.values())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true')
    args=parser.parse_args()
    while not render() and args.follow:
        time.sleep(60)
