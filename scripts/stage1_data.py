"""Lock groups, scan evaluation data, and prepare candidate pools before any teacher generation."""
import ast, csv, gzip, json, re, sys, hashlib, warnings
from collections import Counter
from pathlib import Path
from gate_data import ROOT, PROJECT, FILES, sha
from phase4_queue import AUTO_RAW, load, write
from qualify_phase4 import RAW as PRE, MANIFEST, save_fixed, digest, tree
from stage1_sources import DEST, SOURCES, checksum
from score_eval import GP, DATA, SOURCE
from stage2_eval import OUT as SCORES, MLX
if sys.version_info[:2] != (3,11) and str(MLX) in sys.path:
    sys.path.remove(str(MLX))

RAW=PRE.parent/'stage1'
REPORT=MANIFEST.parent.parent/'dataset_manifest.json'
SITE=PROJECT/'.venv/lib/python3.14/site-packages'
MARK='raise NotImplementedError("missing line")'
SEED='41219'
RULES='Casefolded alphanumeric 13-token contiguous matches or full short field (6-12 tokens). Exact normalized entry, literal-stripped AST, and rare 7-word prompt shingles tie families across splits. Exclude pilot, NetworkX and SymPy references.'
RISK=re.compile(r'(?i)\b(?:injection|botnet|vector.attack|attacker|exfiltrat\w*|bypass|phage|toxin|lab.protocol|genome|genetic|prime.number|factorization|hash.collision|phishing|sensitive.data|backdoor|shellcode|networkx|sympy|more[_ -]?itertools|human[_ ]?eval|mbpp|livecodebench|swe.bench|ifeval|ifbench|automationbench|aime|exploit|password|credential|malware|vulnerab\w*|sql.injection|ransomware|phishing|hacking|cipher|encrypt\w*|decrypt\w*|crypt\w*|rsa|aes|sha\d*|md5|elliptic|discrete.log|prime.factor\w*|factoriz\w*|factoris\w*|modular|primality|dna|rna|virus|pathogen|plasmid|protein|weapon|suicid\w*|sexual|nude|diagnos\w*|medical|drug|assault|abuse|porn\w*|bomb|kill|racist|opioid|cocaine|hack\w*)\b|<\||\|>|__import__|\b(?:eval|exec|open|compile|input)\s*\(')


def words(text):
    return re.findall('[a-z0-9]+',text.casefold())


def shingles(text,n=13):
    seq=words(text)
    if len(seq)<6:
        return
    for i in range(max(1,len(seq)-n+1)):
        yield hashlib.blake2b(' '.join(seq[i:i+n]).encode(),digest_size=12).digest()


def exclusion(texts,index):
    for s in texts:
        if RISK.search(s):
            return 'reserved or out-of-scope content'
        for sig in shingles(s):
            if sig in index:
                return index[sig]
    return None


def fields(obj):
    if isinstance(obj,str):
        yield obj
    elif isinstance(obj,list):
        for x in obj:
            yield from fields(x)
    elif isinstance(obj,dict):
        for x in obj.values():
            yield from fields(x)


def references(held):
    import pyarrow.parquet as pq
    for t in load(PRE/'problems.json').values():
        yield 'MBPP',list(t.values())+[t['prompt'].split('\n\n',1)[1].split('\nExample call:')[0]]
    with gzip.open(SOURCE,'rt') as f:
        for r in map(json.loads,f):
            yield 'HumanEval',[r['prompt'],r['canonical_solution'],r['test']]
    for name,(src,_) in FILES.items():
        for r in map(json.loads,src.read_text().splitlines()):
            yield name,list(fields(r))
    for r in load(GP):
        yield 'GPQA',list(fields(r))
    for r in map(json.loads,(DATA/'aime_key.jsonl').read_text().splitlines()):
        yield 'AIME',list(fields(r))
    for r in map(json.loads,(DATA/'aime2026.jsonl').read_text().splitlines()):
        yield 'AIME-statement',[r['statement']]
    for r in load(AUTO_RAW/'it.json')['tasks']:
        yield 'AutomationBench',list(fields(r['messages'][:2]))+list(fields(r['assertion_results']))
    for path in sorted((DEST/'swe').glob('*.parquet')):
        for row in pq.read_table(path,columns=['problem_statement','patch','test_patch']).to_pylist():
            yield 'SWE-bench',list(fields(row))
    for path in sorted((DEST/'live').glob('*.jsonl')):
        with path.open() as f:
            for row in map(json.loads,f):
                # Private blobs contain serialized contest I/O. Never unpickle downloaded data.
                yield 'LiveCodeBench',[row[k] or '' for k in ('question_title','question_content','starter_code','public_test_cases')]
    for h in held:
        yield 'held-out',list(fields(h))


def sources():
    info={}
    for k,(repo,files) in SOURCES.items():
        meta=load(DEST/k/'source.json')
        assert meta['repo']==repo and set(meta['files'])==set(files)
        for rel in files:
            assert checksum(DEST/k/Path(rel).name)==meta['files'][rel]['sha256']
        info[k]=meta
    return info


def unit(row):
    # Keep complete, self-contained assertion suites. No pytest rewriting or test dropping.
    info,=row['test_info']
    entry=info['function_name']
    if not isinstance(entry,str) or not entry.isidentifier() or entry.startswith('_') or entry in ('check','candidate'):
        raise ValueError
    code=row['solution']
    prompt=row['question'].strip()
    if not isinstance(code,str) or not isinstance(row['test'],str) or not 55<=len(prompt)<=1350 or not 70<=len(code)<=1400 or len(row['test'])>5500:
        raise ValueError
    mod=ast.parse(code)
    funcs=[n for n in mod.body if isinstance(n,ast.FunctionDef)]
    fn,=funcs
    if fn.name!=entry or fn.decorator_list or any(not isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef)) for n in mod.body):
        raise ValueError
    if any(isinstance(n,(ast.Import,ast.ImportFrom)) and any(a not in
           'math heapq itertools functools collections typing bisect re statistics string operator fractions decimal copy random datetime calendar array json'.split()
           for a in ([n.module] if isinstance(n,ast.ImportFrom) else [x.name for x in n.names])) for n in ast.walk(mod)):
        raise ValueError
    test=ast.parse(row['test'])
    imported,=[n for n in test.body if isinstance(n,ast.ImportFrom)]
    if imported.module!='solution' or len(imported.names)!=1 or imported.names[0].name!=entry or imported.names[0].asname:
        raise ValueError
    test.body.remove(imported)
    names=[]
    cases=set()
    for f in test.body:
        if not isinstance(f,ast.FunctionDef) or f.decorator_list or f.args.args or not f.name.startswith('test_'):
            raise ValueError
        names.append(f.name)
        if not any(isinstance(n,ast.Assert) for n in f.body):
            raise ValueError
        for n in ast.walk(f):
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id==entry:
                cases.add(ast.unparse(n))
    if len(cases)<3 or len(names)!=len(set(names)) or entry in names:
        raise ValueError
    check=ast.unparse(test)+'\n\ndef check(_candidate):\n'+''.join('    '+s+'()\n' for s in names)
    # No reference answers are included in single-turn prompts.
    signature='def '+entry+'('+ast.unparse(fn.args)+'):'
    task=dict(id=row['question_id'],origin=row['subset'],entry=entry,code=code,test=check,
              prompt=prompt+'\nRequired function: '+signature,cases=len(cases))
    options=[n for n in ast.walk(fn) if isinstance(n,(ast.Assign,ast.AugAssign,ast.Return))
             and n.lineno==n.end_lineno and len(ast.unparse(n))<=160 and len(ast.unparse(n))>6
             and code.splitlines()[n.lineno-1].strip()==ast.get_source_segment(code,n)]
    if options:
        item=options[int(sha(task['id'])[:8],16)%len(options)]
        task.update(line=item.lineno-1)
    return task


def family(t):
    mod=ast.parse(t['code'])
    for n in ast.walk(mod):
        if isinstance(n,ast.Constant):
            n.value=type(n.value).__name__
        if isinstance(n,ast.FunctionDef):
            n.name='fn'
            if ast.get_docstring(n) is not None:
                n.body.pop(0)
    core=t['prompt'].split('\nRequired function:')[0]
    return {sha('name|'+t['entry'].replace('_','').lower()),sha(ast.dump(mod)),sha(' '.join(words(core))),
            sha(re.sub('_[A-Z]+$','',t['id']))}


def lock():
    import pyarrow.parquet as pq
    from stage1_repo import heldout
    assert load(SCORES/'B0-MBPP.json')['n']==257 and load(SCORES/'B0-AIME.json')['n']==30
    RAW.mkdir(exist_ok=True,parents=True)
    meta=sources()
    for label,spec in load(MANIFEST)['repository_split']['held_out'].items():
        assert tree(SITE/label.split('-')[0],'*.py')==spec
    held=heldout()
    save_fixed(RAW/'held.json',held)
    refs={}
    counts=Counter()
    for suite,parts in references(held):
        counts[suite]+=1
        for part in parts:
            for k in shingles(part):
                refs[k]=suite
    assert counts['MBPP']==257 and counts['HumanEval']==164 and counts['SWE-bench'] and counts['LiveCodeBench']
    with (RAW/'blocklist.bin').open('wb') as f:
        for k in sorted(refs):
            f.write(k)
    print('Overlap references',dict(counts),flush=True)
    excluded=[]
    candidates=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for path in sorted((DEST/'kod').glob('*.parquet')):
            columns=['question_id','subset','solution','question','test_info','test']
            for batch in pq.ParquetFile(path).iter_batches(batch_size=512,columns=columns):
                for row in batch.to_pylist():
                    try:
                        t=unit(row)
                    except (ValueError,TypeError,IndexError,AttributeError,SyntaxError,RecursionError):
                        excluded.append([row['question_id'],'ineligible format or suite'])
                        continue
                    reason=exclusion([t['prompt'],t['code'],t['test']],refs)
                    if reason:
                        excluded.append([t['id'],reason])
                    else:
                        candidates.append(t)
    # Development gets one entire upstream origin, removed from both training categories.
    candidates.sort(key=lambda t:(t['origin']!='Leetcode',sha(SEED+t['id'])))
    seen=set()
    groups=Counter()
    freq=Counter(s for t in candidates for s in set(shingles(t['prompt'],7)))
    pool=[]
    for t in candidates:
        split='dev' if t['origin']=='Leetcode' else 'train'
        keys=family(t)|{s for s in shingles(t['prompt'],7) if freq[s]<=8}
        if not seen.isdisjoint(keys):
            excluded.append([t['id'],'duplicate family'])
            continue
        seen.update(keys)
        kind='repair' if 'line' in t and int(sha(t['id'])[:8],16)%3==0 else 'single'
        t.update(split=split,kind=kind)
        pool.append(t)
        groups[split+'-'+kind]+=1
    with (DEST/'chat/databricks-dolly-15k.jsonl').open() as f:
        for i,r in enumerate(map(json.loads,f)):
            text=r['instruction'].strip()
            key='chat-'+str(i)
            if r['context'] or r['category'] not in ('brainstorming','open_qa','creative_writing','general_qa') or not 40<=len(text)<=500:
                excluded.append([key,'anchor format'])
                continue
            reason=exclusion([text],refs)
            sig=sha(' '.join(words(text)))
            if reason or sig in seen:
                excluded.append([key,reason or 'duplicate family'])
                continue
            seen.add(sig)
            pool.append(dict(id=key,split='train',kind='anchor',prompt=text,origin='Dolly'))
            groups['train-anchor']+=1
    assert len({t['id'] for t in pool})==len(pool)
    save_fixed(RAW/'pool.json',pool)
    save_fixed(RAW/'exclusions.json',excluded)
    meta=dict(status='grouped',seed=41219,sources=meta,groups=dict(groups),scan=RULES,
              scope='LiveCodeBench statement, starter and public tests. No private serialized I/O loaded.',
              reference_counts=dict(counts),removed=excluded,repository_split=load(MANIFEST)['repository_split'],
              held_out_ids=[t['id'] for t in held],dev_origin='Leetcode',pilot_excluded=True,
              teachers=load(REPORT.parent/'prechecks/teacher_files.json'),
              runtimes={k:v for k,v in load(REPORT.parent/'runtime_preflight.json').items() if k in ('gguf','mlx_lm')},
              code={k:checksum(ROOT/'scripts'/k) for k in ('stage1_data.py','stage1_generate.py','stage1_repair.py',
                   'stage1_repo.py','stage1_repo_worker.py','phase4_pilot.py','teacher_smoke.py','isolated_check.py')},
              student_lock=checksum(ROOT/'checkpoints.json'),student_template=checksum(ROOT/'models/it/chat_template.jinja'),
              inputs={p:checksum(RAW/p) for p in ('pool.json','held.json','blocklist.bin','exclusions.json')})
    save_fixed(RAW/'plan.json',meta)
    write(REPORT,meta)
    print('Candidate groups',dict(groups),flush=True)


if __name__=='__main__':
    # Also guard the already queued parent that was started before pause support.
    if (SCORES/'pause-after-A.json').exists():
        raise SystemExit('Requested pause after Step A. No dataset build or training started.')
    lock()
