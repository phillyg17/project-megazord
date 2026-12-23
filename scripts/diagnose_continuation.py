"""Check full turn termination on archived histories, outside the benchmark."""
import copy
import json
from jinja2.sandbox import ImmutableSandboxedEnvironment
from diagnose_automation import ROOT,OUT,FIXTURES,sha
from phase4_automation import Decoder,parse,render_it as render,normalize,encode,tok,mx,CHUNK,CAP

template_file=ROOT/'models/bolt/chat_template.jinja'
bolt=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,
      extensions=['jinja2.ext.loopcontrols']).from_string(template_file.read_text())
thinking_start='<|channel>thought\n'

def check(model,messages,tools,thinking):
    history=normalize(messages)
    native=render(history,tools)
    text=bolt.render(messages=history,tools=tools,bos_token='<bos>',enable_thinking=thinking,
                     conversational_mode=False,add_generation_prompt=True)
    assert text.endswith('<tool_response|>'+ (thinking_start if thinking else ''))
    ids=encode(text)
    model.clear()
    for i in range(0,len(ids),CHUNK):
        logits=model.head(mx.array([ids[i:i+CHUNK]]),cache=model.cache)
        mx.eval(logits,[c.state for c in model.cache])
    generation=[]
    stop=None
    for _ in range(CAP):
        next_id=mx.argmax(logits[0,-1]).item()
        if next_id in (1,106,50):
            stop=next_id
            break
        generation.append(next_id)
        logits=model.head(mx.array([[next_id]]),cache=model.cache)
    result=tok.decode(generation,skip_special_tokens=False)
    closed=not thinking or '<channel|>' in result
    if thinking:
        result=result.split('<channel|>',1)[1] if closed else ''
    message=parse(result)
    calls=message.get('tool_calls',[])
    allowed={tool['function']['name'] for tool in tools}
    return dict(thinking=thinking,original_prompt_unchanged=ids==native,output_tokens=len(generation),
                stop_id=stop,channel_closed=closed,parsed_calls=len(calls),
                named_tools_valid=all(c['function']['name'] in allowed for c in calls) if calls else None,
                visible_text=bool(message.get('content')),malformed_call='<|tool_call>' in message.get('content',''),
                response_present=bool(message.get('content') or calls))

def main():
    data=json.loads(FIXTURES.read_text())
    rows=[]
    model=None
    for case in data['cases']:
        if model is None or model.arm!=case['arm']:
            del model
            mx.clear_cache()
            model=Decoder(case['arm'])
        mixed=any(m.get('tool_calls') and m.get('content') for m in case['messages'])
        for thinking in ([False,True] if mixed else [True]):
            r=check(model,case['messages'],data['tools'],thinking)
            r.update(task=case['name'],arm=case['arm'],mixed=mixed)
            print(r,flush=True)
            rows.append(r)
            dst=OUT/'automation_continuation.json'
            dst.write_text(json.dumps(dict(template_sha256=sha(template_file.read_bytes()),rows=rows),indent=2)+'\n')

if __name__=='__main__':main()
