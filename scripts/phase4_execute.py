"""Continue from the already running Step A. One process per stage, no benchmark reruns."""
import fcntl, os, subprocess, sys, time
from pathlib import Path
from phase4_queue import load, write, now
from stage2_eval import RAW, OUT, CAP, ROOT, MLX
from stage1_data import RAW as TRAIN, REPORT, checksum
from stage2_train import ARMS, POLICY
from qualify_phase4 import GRADER, CLIENT, save_fixed

STATE=OUT/'execution.json'
PY=Path(sys.executable)
env={k:v for k,v in os.environ.items() if k in ('HOME','LANG','PATH','TMPDIR','USER')}
env.update(PYTHONHASHSEED='0',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',DO_NOT_TRACK='1',
           PYTHON_DOTENV_DISABLED='1',TOKENIZERS_PARALLELISM='false')
state=load(STATE) if STATE.exists() else dict(completed=[])


def update(job,status):
    state.update(job=job,status=status,time=now())
    write(STATE,state)
    print(now(),job,status,flush=True)


def run(name,script,*args,python=PY):
    if name in state['completed']:
        return
    update(name,'running')
    settings=dict(env,PYTHONPATH=str(MLX)) if python==PY else env
    subprocess.run([str(python),'-B','-u',str(ROOT/'scripts'/script),*args],env=settings,cwd=ROOT,check=True)
    state['completed'].append(name)
    update(name,'complete')


def verify_base():
    from checkpoints import check,folder,SPECS
    for f,meta in SPECS['it']['files'].items():
        check(folder('it')/f,meta)


def main():
    if not __debug__ or sys.version_info[:2]!=(3,11):
        raise RuntimeError('Use Python 3.11 with assertions enabled')
    TRAIN.mkdir(exist_ok=True,parents=True)
    with (TRAIN/'driver.lock').open('a') as guard,(RAW.parent/'queue.lock').open('a') as queue:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        update('A · pending baseline scores','waiting')
        fcntl.flock(queue,fcntl.LOCK_EX)
        for suite,n in [('MBPP',257),('AIME',30)]:
            row=load(OUT/('B0-'+suite+'.json'))
            assert len(row['grades'])==row['n']==n
            assert row['sha256']==checksum(RAW/('B0-'+suite+'.jsonl'))
        if (OUT/'pause-after-A.json').exists():
            update('A · scores complete','paused')
            return
        update('B · input lock','running')
        verify_base()
        run('B · grouped splits and overlap scan','stage1_data.py',python=CLIENT)
        for source in ('cascade','muse','it','lock'):
            run('B · '+source,'stage1_generate.py',source)
        assert load(REPORT)['status']=='locked'
        update('C · verify frozen base and policy','running')
        verify_base()
        files=['stage2_eval.py','stage2_train.py','stage2_compare.py','phase4_arch.py','run_eval.py',
               'stage1_repo.py','stage1_repair.py','stage1_repo_worker.py','grade_human.py','isolated_check.py']
        save_fixed(OUT/'code-lock.json',dict(policy=POLICY,dataset=checksum(REPORT),
                    code={f:checksum(ROOT/'scripts'/f) for f in files}))
        for arm in ARMS:
            run('C · train '+arm,'stage2_train.py',arm)
        verify_base()
        for arm in ('B0',*ARMS):
            run('C · development '+arm,'stage2_compare.py','coding',arm,'dev')
        run('C · choose architecture','stage2_compare.py','select')
        for arm in ('B0',*ARMS):
            run('C · repository repairs '+arm,'stage2_compare.py','coding',arm,'repo')
        for suite in CAP:
            for arm in ARMS:
                run('C · '+suite+' '+arm,'stage2_compare.py','infer',arm,suite)
                runtime=GRADER if suite in ('IFBench','IFEval') else PY
                run('C · score '+suite+' '+arm,'stage2_compare.py','score',arm,suite,python=runtime)
        run('C · publish decision','stage2_compare.py','decision')
        update('A → B → C','finished')


if __name__=='__main__':
    try:
        main()
    except BaseException:
        if state.get('job'):
            update(state['job'],'blocked')
        raise
