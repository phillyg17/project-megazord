"""Fetch only public data files. Resolve each repository once and verify its LFS digest."""
import hashlib, json, subprocess
from pathlib import Path
from phase4_queue import ROOT, load, write

DEST=ROOT/'models/phase4/sources'
SOURCES={
 'kod':('KodCode/KodCode-V1',[f'data/train-{i:05}-of-00015.parquet' for i in (0,6,12)]),
 'chat':('databricks/databricks-dolly-15k',['databricks-dolly-15k.jsonl']),
 'swe':('princeton-nlp/SWE-bench',['data/test-00000-of-00001.parquet','data/dev-00000-of-00001.parquet']),
 'live':('livecodebench/code_generation_lite',['test'+str(i or '')+'.jsonl' for i in (0,2,3,4,5,6)])}
CURL=['curl','--fail','--silent','--show-error','--location','--retry','4','--connect-timeout','30',
      '--proto','=https','--proto-redir','=https']

def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def fetch():
    DEST.mkdir(parents=True,exist_ok=True)
    for name,(repo,files) in SOURCES.items():
        folder=DEST/name
        folder.mkdir(exist_ok=True)
        lock=folder/'source.json'
        if not lock.exists():
            meta=json.loads(subprocess.check_output(CURL+[f'https://huggingface.co/api/datasets/{repo}?blobs=true']))
            entries={row['rfilename']:row['lfs'] for row in meta['siblings'] if row['rfilename'] in files}
            assert set(entries)==set(files)
            write(lock,dict(repo=repo,revision=meta['sha'],license=meta.get('cardData',{}).get('license'),
                            files=entries))
        spec=load(lock)
        assert spec['repo']==repo and set(spec['files'])==set(files)
        for rel in files:
            dest=folder/Path(rel).name
            entry=spec['files'][rel]
            if not dest.exists():
                tmp=dest.with_suffix(dest.suffix+'.part')
                url=f"https://huggingface.co/datasets/{repo}/resolve/{spec['revision']}/{rel}"
                print('Fetching',rel,entry['size'],'bytes',flush=True)
                subprocess.run(CURL+[url,'--output',str(tmp)],check=True)
                if tmp.stat().st_size!=entry['size'] or checksum(tmp)!=entry['sha256']:
                    raise ValueError('Source digest mismatch '+rel)
                tmp.replace(dest)
            elif checksum(dest)!=entry['sha256']:
                raise ValueError('Local digest mismatch '+rel)
            print('Verified',name,rel,flush=True)

if __name__=='__main__':
    fetch()
