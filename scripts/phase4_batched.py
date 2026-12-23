"""Concurrent independent AutomationBench tasks with one MLX model on the main thread."""
import argparse
from collections import OrderedDict
from concurrent.futures import Future
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Queue, Empty
import secrets
import subprocess
import threading
import time

from mlx_lm.generate import BatchGenerator
import phase4_automation as ab
from phase4_queue import load, now, write

WIDTH=14

class GreedyHead:
    def __init__(self, head):
        self.head=head
        self.make_cache=head.make_cache
        self.layers=head.layers

    def __call__(self, inputs, cache=None):
        # Preserve BF16 logit ordering when BatchGenerator normalizes before argmax.
        return self.head(inputs,cache=cache).astype(ab.mx.float32)

class Gateway(threading.local):
    # ab.Handler reads last_event on its HTTP thread after reply().
    def __init__(self, arm, incoming):
        self.arm=arm
        self.incoming=incoming

    def reply(self, body):
        future=Future()
        self.incoming.put((body,future))
        data,self.last_event=future.result()
        return data

class Server(ThreadingHTTPServer):
    request_queue_size=32

class Engine:
    def __init__(self, decoder):
        self.arm=decoder.arm
        self.incoming=Queue()
        self.pending={}
        self.jobs={}
        self.recent=OrderedDict()
        self.generated=0
        self.started=None
        self.steps=0
        self.gen=BatchGenerator(GreedyHead(decoder.head),stop_tokens=[[1],[106],[50]],
            max_tokens=ab.CAP,completion_batch_size=WIDTH,prefill_batch_size=1,
            prefill_step_size=ab.CHUNK)

    def add(self, body, future):
        messages=body['messages']
        ids=ab.render(messages,body.get('tools') or [])
        if len(ids)>=ab.WINDOW:
            future.set_exception(OverflowError('maximum context length exceeded'))
            return
        key=ab.sha(json.dumps(ids))
        if key in self.recent:
            future.set_result(self.recent[key])
            return
        if key in self.pending:
            self.pending[key].append(future)
            return
        if self.started is None:
            self.started=time.monotonic()
        uid=self.gen.insert([ids],[min(ab.CAP,ab.WINDOW-len(ids))])[0]
        self.pending[key]=[future]
        self.jobs[uid]=(key,len(ids),messages[-1]['role']=='tool',[])

    def step(self):
        while True:
            try:
                item=self.incoming.get(timeout=0 if self.jobs else .2)
            except Empty:
                break
            self.add(*item)
        if not self.jobs:
            return
        _,responses=self.gen.next()
        self.generated+=len(responses)
        self.steps+=bool(responses)
        if responses and (self.steps==1 or self.steps%128==0):
            print(now(),'batch',len(responses),'pending',len(self.jobs),'output tokens',self.generated,
                  'aggregate tok/s',round(self.generated/(time.monotonic()-self.started),1),
                  'peak GB',round(ab.mx.get_peak_memory()/1e9,2),flush=True)
        for r in responses:
            key,n,prefilled,tokens=self.jobs[r.uid]
            if r.finish_reason!='stop':
                tokens.append(r.token)
            if r.finish_reason is None:
                continue
            del self.jobs[r.uid]
            stop=r.token if r.finish_reason=='stop' else None
            count=len(tokens)+int(stop is not None)
            text,reasoning,unclosed=ab.visible_output(tokens,prefilled)
            msg=ab.parse(text)
            reason='tool_calls' if msg.get('tool_calls') and stop is not None else r.finish_reason
            usage=dict(prompt_tokens=n,completion_tokens=count,total_tokens=n+count,
                       prompt_tokens_details=dict(cached_tokens=0),
                       completion_tokens_details=dict(reasoning_tokens=reasoning))
            event=dict(prompt_sha256=key,finish=reason,stop_id=stop,unclosed=unclosed,
                       empty=not(msg.get('content') or msg.get('tool_calls')),reasoning_tokens=reasoning,
                       calls=len(msg.get('tool_calls') or []),engine='batch')
            reply=dict(id='chatcmpl-'+secrets.token_hex(8),model=self.arm,object='chat.completion',
                       created=int(time.time()),choices=[dict(index=0,finish_reason=reason,message=msg)],usage=usage)
            self.recent[key]=(reply,event)
            if len(self.recent)>128:
                self.recent.popitem(last=False)
            for future in self.pending.pop(key):
                future.set_result((reply,event))

def smoke(engine):
    futures=[]
    for number in [47,28,47]:
        tool=dict(type='function',function=dict(name='lookup_bin',description='Find a label by bin number',
            parameters=dict(type='object',properties={'number':{'type':'integer'}},required=['number'])))
        body=dict(messages=[dict(role='user',content=f'Use lookup_bin to get the label of bin {number}. Reply with only the returned label.')],tools=[tool])
        futures.append(Future())
        engine.add(body,futures[-1])
    assert len(engine.jobs)==2
    while engine.jobs:
        engine.step()
    assert futures[0].result()[0] is futures[2].result()[0]
    for future,number in zip(futures,[47,28]):
        reply,event=future.result()
        fn=reply['choices'][0]['message']['tool_calls'][0]['function']
        assert fn['name']=='lookup_bin' and json.loads(fn['arguments'])=={'number':number}
        assert not event['unclosed'] and not event['empty']
    print('Batch routing and deduplication passed',flush=True)
    engine.recent.clear()
    engine.generated=engine.steps=0
    engine.started=None

def serve(arm,raw,events,engine):
    key=secrets.token_hex(16)
    with Server(('127.0.0.1',ab.PORT),ab.Handler) as server:
        server.key=key
        server.decoder=Gateway(arm,engine.incoming)
        server.events=events
        server.failed=False
        server.overflows=0
        cmd=[str(ab.AB/'.venv/bin/python'),'-B',str(ab.CLIENT),'--model',arm,
             '--base-url',f'http://127.0.0.1:{ab.PORT}/v1','--domains','all','--public-only',
             '--toolset','api','--max-steps','50','--max-concurrent',str(WIDTH),
             '--extra-body',json.dumps(dict(temperature=0,max_tokens=ab.CAP)),
             '--export-json',str(raw),'--save-every','1','--no-ensure-complete']
        env={k:v for k,v in os.environ.items() if k in ('HOME','LANG','PATH','TMPDIR','USER')}
        env.update(OPENAI_API_KEY=key,PYTHON_DOTENV_DISABLED='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
                   PYTHONUNBUFFERED='1',NO_PROXY='127.0.0.1,localhost',DO_NOT_TRACK='1')
        proc=subprocess.Popen(cmd,cwd=ab.AB,env=env)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        try:
            while proc.poll() is None:
                engine.step()
                if server.failed:
                    raise RuntimeError('local inference failed')
            if proc.returncode or server.failed or engine.jobs:
                raise RuntimeError('AutomationBench did not finish cleanly')
        finally:
            server.shutdown()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

def run(arm):
    raw=ab.RAW/f'{arm}.json'
    events=ab.RAW/f'{arm}-turns.jsonl'
    lock=ab.RAW/f'{arm}-config.json'
    config=dict(load(ab.RAW/'it-config.json'),arm=arm)
    assert config['source']==ab.sha(Path(ab.__file__).read_bytes())
    assert config['client']==ab.sha(ab.CLIENT.read_bytes()) and config['template']==ab.sha(ab.BOLT.read_bytes())
    assert config['run_id']==ab.RUN_ID and config['cap']==ab.CAP and config['limit']==ab.WINDOW
    if lock.exists():
        assert load(lock)==config
    else:
        write(lock,config)
    manifest=ab.OUT/f'automation-{arm}-execution.json'
    if not raw.exists():
        ckpt=Path(str(raw)+'.ckpt')/'results.jsonl'
        rows=[json.loads(s) for s in ckpt.read_text().splitlines()] if ckpt.exists() else []
        saved={r['info']['task_name']:r['reward'] for r in rows}
        assert len(saved)==len(rows)
        history=load(manifest) if manifest.exists() else []
        history.append(dict(started=now(),engine='mlx_lm.BatchGenerator',width=WIDTH,
            engine_sha256=ab.sha(Path(__file__).read_bytes()),saved=saved,
            prior_events=len(events.read_text().splitlines()) if events.exists() else 0))
        write(manifest,history)
        print(now(),'Resuming with',len(rows),'saved tasks, concurrency',WIDTH,flush=True)
        decoder=ab.Decoder(arm)
        ab.smoke(decoder)
        engine=Engine(decoder)
        try:
            smoke(engine)
            serve(arm,raw,events,engine)
        finally:
            engine.gen.close()
    assert raw.is_file()
    # Reuse all original export and scoring checks on the complete harness output.
    ab.run(arm)
    if manifest.exists():
        scores={t['name']:t['score'] for t in load(raw)['tasks']}
        for launch in load(manifest):
            assert all(scores[k]==v for k,v in launch['saved'].items())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=ab.ARMS)
    run(parser.parse_args().arm)
