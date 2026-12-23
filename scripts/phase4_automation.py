"""Offline AutomationBench Public 1.5 with serial BF16 Gemma inference."""
import argparse, copy, json, os, re, secrets, subprocess, sys, time, traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from gate_data import ROOT, sha
from phase4_context import fork, ARMS, CHUNK
from run_eval import Head, load, mx, template, encode, tok
from transfer_model import build
from mlx_lm.tool_parsers.gemma4 import parse_tool_call
from jinja2.sandbox import ImmutableSandboxedEnvironment
from phase4_queue import RUN_ID,AUTO_OUT as OUT,AUTO_RAW as RAW,automation_issues,write

AB=ROOT.parent/'lfm3_long_context/third_party/AutomationBench'
CLIENT=Path(__file__).with_name('automation_local_client.py').resolve()
BOLT=ROOT/'models/bolt/chat_template.jinja'
BOLT_TEMPLATE=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,
    extensions=['jinja2.ext.loopcontrols']).from_string(BOLT.read_text())
THOUGHT='<|channel>thought\n'
END_THOUGHT='<channel|>'
PORT=18154
WINDOW=65536
CAP=2048

def normalize(messages):
    messages=copy.deepcopy(messages)
    for msg in messages:
        for call in msg.get('tool_calls') or []:
            fn=call['function']
            if isinstance(fn['arguments'],str): fn['arguments']=json.loads(fn['arguments'])
    return messages

def render_it(messages,tools):
    return encode(template.render(messages=normalize(messages),tools=tools,bos_token='<bos>',
        enable_thinking=False,conversational_mode=False,add_generation_prompt=True))

def render(messages,tools):
    text=BOLT_TEMPLATE.render(messages=normalize(messages),tools=tools,bos_token='<bos>',
        enable_thinking=True,conversational_mode=False,add_generation_prompt=True)
    assert text.startswith('<bos><|turn>system\n<|think|>\n')
    if messages[-1]['role']=='tool':
        assert text.endswith('<tool_response|>'+THOUGHT)
    return encode(text)

def visible_output(tokens,prefilled):
    # After tools, the template itself supplies the channel opening.
    visible=[]
    inside=prefilled
    reasoning=0
    for token in tokens:
        if token==tok.token_to_id('<|channel>'):
            inside=True
        if inside:
            reasoning+=1
            if token==tok.token_to_id(END_THOUGHT):
                inside=False
        elif token!=tok.token_to_id(END_THOUGHT):
            visible.append(token)
    return tok.decode(visible,skip_special_tokens=False),reasoning,inside

def parse(text):
    text=re.sub(r'<\|channel>thought\n.*?<channel\|>','',text,flags=re.S)
    matches=re.findall(r'<\|tool_call>(.*?)<tool_call\|>',text,re.S)
    calls=[]
    for payload in matches:
        try:
            fn=parse_tool_call(payload)
            if not isinstance(fn,dict):raise ValueError('ambiguous tool call')
            fn['arguments']=json.dumps(fn['arguments'])
            calls.append(dict(id=f'call_{secrets.token_hex(8)}',type='function',function=fn))
        except (ValueError,KeyError):
            return dict(role='assistant',content=text)
    msg=dict(role='assistant',content=re.sub(r'<\|tool_call>.*?<tool_call\|>','',text,flags=re.S).strip())
    if calls:msg['tool_calls']=calls
    return msg

class Decoder:
    def __init__(self,arm):
        self.arm=arm
        self.last_reply=None
        self.last_digest=None
        self.head=Head(build('middle') if arm=='layers14_27' else load(arm))
        self.clear()
    def clear(self):
        self.prefix=[]
        self.cache=self.head.make_cache()
    def reply(self,body):
        ids=render(body['messages'],body.get('tools') or [])
        digest=sha(json.dumps(ids))
        if digest==self.last_digest:
            print('Deduplicated repeated request',digest,flush=True)
            return self.last_reply
        if len(ids)>=WINDOW:
            raise OverflowError('maximum context length exceeded')
        if len(ids)<=len(self.prefix) or ids[:len(self.prefix)]!=self.prefix:
            self.clear()
        cached=len(self.prefix)
        for i in range(cached,len(ids),CHUNK):
            h=self.head.m.model(mx.array([ids[i:i+CHUNK]]),cache=self.cache)
            mx.eval(h,[c.state for c in self.cache])
        self.prefix=ids
        state=fork(self.cache)
        logits=self.head.m.model.embed_tokens.as_linear(h[:,-1:,:])
        from mlx_lm.models.gemma4_text import logit_softcap
        logits=logit_softcap(self.head.m.final_logit_softcapping,logits)
        generated=[]
        reason='length'
        for pos in range(min(CAP,WINDOW-len(ids))):
            token=mx.argmax(logits[0,-1]).item()
            if token in (1,106,50):
                reason='stop'
                break
            generated.append(token)
            logits=self.head(mx.array([[token]]),cache=state)
        text,reasoning,unclosed=visible_output(generated,body['messages'][-1]['role']=='tool')
        msg=parse(text)
        if msg.get('tool_calls') and reason!='length':reason='tool_calls'
        empty=not (msg.get('content') or msg.get('tool_calls'))
        usage=dict(prompt_tokens=len(ids),completion_tokens=pos+1,total_tokens=len(ids)+pos+1,
                   prompt_tokens_details=dict(cached_tokens=cached),
                   completion_tokens_details=dict(reasoning_tokens=reasoning))
        self.last_event=dict(prompt_sha256=digest,finish=reason,stop_id=token if reason!='length' else None,
                             unclosed=unclosed,empty=empty,reasoning_tokens=reasoning,
                             calls=len(msg.get('tool_calls') or []))
        self.last_reply=dict(id='chatcmpl-'+secrets.token_hex(8),model=self.arm,object='chat.completion',
                    created=int(time.time()),choices=[dict(index=0,finish_reason=reason,message=msg)],usage=usage)
        self.last_digest=digest
        return self.last_reply

def smoke(decoder):
    tool=dict(type='function',function=dict(name='lookup_bin',description='Find a label by bin number',
        parameters=dict(type='object',properties={'number':{'type':'integer'}},required=['number'])))
    messages=[dict(role='user',content='Use lookup_bin to get the label of bin 47. Reply with only the returned label.')]
    body=dict(messages=messages,tools=[tool])
    first=decoder.reply(body)['choices'][0]['message']
    assert decoder.reply(body) is decoder.last_reply
    call=first['tool_calls'][0]
    assert call['function']['name']=='lookup_bin' and json.loads(call['function']['arguments'])=={'number':47}
    messages.extend([first,dict(role='tool',tool_call_id=call['id'],content='COBALT-92')])
    second=decoder.reply(body)
    assert second['usage']['prompt_tokens_details']['cached_tokens']>0
    assert second['usage']['completion_tokens_details']['reasoning_tokens']>0
    assert not decoder.last_event['empty'] and not decoder.last_event['unclosed']
    print('Two-turn native tool and cache check',decoder.arm,second['usage'],flush=True)
    decoder.clear()

class Handler(BaseHTTPRequestHandler):
    def send(self,obj,code=200):
        body=json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        if self.path!='/v1/chat/completions' or self.headers.get('Authorization')!='Bearer '+self.server.key:
            self.send_error(403)
            return
        start=time.monotonic()
        try:
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert body['model']==self.server.decoder.arm and not body.get('stream')
            data=self.server.decoder.reply(body)
        except OverflowError:
            self.server.overflows+=1
            self.send({'error':{'message':'maximum context length exceeded','code':'context_length_exceeded'}},400)
            return
        except Exception:
            traceback.print_exc()
            self.server.failed=True
            self.send({'error':{'message':'local inference failed'}},400)
            return
        print(time.ctime(),data['usage'],data['choices'][0]['finish_reason'],round(time.monotonic()-start,2),flush=True)
        event=dict(self.server.decoder.last_event,request_id=data['id'],timestamp=time.time())
        with self.server.events.open('a') as log:
            log.write(json.dumps(event)+'\n')
        try:self.send(data)
        except (BrokenPipeError,ConnectionResetError):pass

def run(arm):
    RAW.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    raw=RAW/f'{arm}.json'
    output=OUT/f'automation-{arm}.json'
    events=RAW/f'{arm}-turns.jsonl'
    config=dict(arm=arm,run_id=RUN_ID,limit=WINDOW,cap=CAP,temperature=0,thinking=True,
                empty_retries=0,task_retries=0,sdk_retries=1,toolset='api',max_steps=50,
                source=sha(Path(__file__).read_bytes()),client=sha(CLIENT.read_bytes()),template=sha(BOLT.read_bytes()))
    lock=RAW/f'{arm}-config.json'
    if lock.exists():assert json.loads(lock.read_text())==config
    else:lock.write_text(json.dumps(config,indent=2))
    if not raw.exists():
        decoder=Decoder(arm)
        smoke(decoder)
        key=secrets.token_hex(16)
        with HTTPServer(('127.0.0.1',PORT),Handler) as server:
            server.key=key
            server.decoder=decoder
            server.events=events
            server.failed=False
            server.overflows=0
            server.timeout=1
            cmd=[str(AB/'.venv/bin/python'),'-B',str(CLIENT),'--model',arm,
                 '--base-url',f'http://127.0.0.1:{PORT}/v1','--domains','all','--public-only',
                 '--toolset','api','--max-steps','50','--max-concurrent','1',
                 '--extra-body',json.dumps(dict(temperature=0,max_tokens=CAP)),
                 '--export-json',str(raw),'--save-every','1','--no-ensure-complete']
            env={k:v for k,v in os.environ.items() if k in ('HOME','LANG','PATH','TMPDIR','USER')}
            env.update(OPENAI_API_KEY=key,PYTHON_DOTENV_DISABLED='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
                       PYTHONUNBUFFERED='1',NO_PROXY='127.0.0.1,localhost',DO_NOT_TRACK='1')
            proc=subprocess.Popen(cmd,cwd=AB,env=env)
            try:
                while proc.poll() is None:
                    server.handle_request()
                    if server.failed:raise RuntimeError('local inference failed')
                if proc.returncode: raise RuntimeError('AutomationBench failed')
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    data=json.loads(raw.read_text())
    meta=data['meta']
    assert meta['benchmark_version'].startswith('1.5') and meta['toolset']=='api' and meta['max_steps']==50
    assert len(data['tasks'])==len(set(r['name'] for r in data['tasks']))==30
    items=[dict(task=r['name'],partial_credit=r['score'],task_completed_correctly=r['passed'],
                model_calls=r['num_model_calls'],tool_calls=r['num_tool_calls'],errors=bool(r.get('errors'))) for r in data['tasks']]
    issues=set(automation_issues(data))
    checkpoint=Path(str(raw)+'.ckpt')/'results.jsonl'
    if checkpoint.exists():
        for row in map(json.loads,checkpoint.read_text().splitlines()):
            if row.get('error') or not row.get('is_completed'):
                issues.add(row['info']['task_name'])
    turns={r['request_id']:r for r in map(json.loads,events.read_text().splitlines())}
    stopped=sum(r['empty'] and r['finish']!='length' for r in turns.values())
    errors=max(len(issues),stopped,meta.get('errors',0),data['summary'].get('tasks_with_errors',0))
    summary=dict(config=config,meta=meta,items=items,interrupted_tasks=sorted(issues),errors=errors,
                 empty_stops=stopped,capped_turns=sum(r['finish']=='length' for r in turns.values()),
                 raw_sha256=sha(raw.read_bytes()))
    if not errors:
        summary.update(partial_credit=sum(r['partial_credit'] for r in items)/30,
                       strict_count=sum(r['task_completed_correctly'] for r in items))
    write(output,summary)
    if errors:raise RuntimeError('Audit interrupted rollouts before reporting')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=ARMS)
    run(parser.parse_args().arm)
