"""Complete the unmodified Gemma comparison on the same two prompt queues as the locked transfer."""
import csv,json,sys
from gate_data import DATA,REPORT,inventory

def parts():
    trial=json.loads((REPORT/'transfers.json').read_text())
    assert trial['selected']=='screen-middle' and 'evaluation' in trial
    groups=json.loads((DATA/'discovery.json').read_text())
    selected={k for members in groups.values() for k in members}
    tasks={k:r for k,r in inventory().items() if r['suite']=='IFBench'}
    parts=[{k:r for k,r in tasks.items() if (k in selected)==screen} for screen in (True,False)]
    assert list(map(len,parts))==[129,171]
    return parts

def run():
    from run_gate import load,run_batch
    run_batch(load('it'),'it-confirmation','IFBench',parts()[1])

def score():
    from score_gate import refs,checked_file,aggregate,compare
    libs=refs()
    output={}
    checks=list(parts())
    for key,labels in [('it',['screen-rebatched','it-confirmation']),
                       ('transfer',['screen-middle','confirm-screen-middle'])]:
        output[key]={}
        for items,label in zip(checks,labels):
            scores=checked_file(label,'IFBench',items,libs)
            output[key].update(scores)
    tasks=inventory()
    result={}
    for split in ('discovery','confirmation','all'):
        rows=[{k:v for k,v in group.items() if split=='all' or tasks[k]['split']==split} for group in output.values()]
        a,b=rows
        result[split]=dict(it=aggregate(a),transfer=aggregate(b),paired=compare(a,b,'prompt_loose'))
        print(split,len(a),result[split]['it']['totals']['prompt_loose'],result[split]['transfer']['totals']['prompt_loose'],result[split]['paired'])
    with (REPORT/'matched_batches.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','split','it','transfer'])
        for k in sorted(output['it']):
            w.writerow([k,tasks[k]['split'],output['it'][k]['prompt_loose'],output['transfer'][k]['prompt_loose']])
    (REPORT/'matched_batches.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    if sys.argv[1:]==['--score']:score()
    else:run()
