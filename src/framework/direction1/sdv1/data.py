"""Immutable SDV1 shards. Keep all rejected tails for audit only."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import yaml

FIELDS = 'doc round step candidate confidence entropy margin h u final'.split()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, record):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False,
                              default=lambda x:x.tolist())+'\n')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def plan(raw):
    return yaml.safe_load((raw/'config.yaml').read_text())


def model_paths(raw):
    paths = []
    for item in plan(raw)['models']:
        folder = Path(os.environ['MLP_MODEL_WEIGHTS']) / item['dir']
        for name,digest in item['files'].items():
            check(sha(folder/name)==digest, 'Model asset '+name)
        paths.append(folder)
    return paths


def validate(z,docs,prompts):
    """Replay every transition independently from the full token audit."""
    from hashlib import sha256
    for key,expected in [('doc_ids',docs),('prompts',prompts),('output',z['reference'])]:
        np.testing.assert_array_equal(z[key],expected)
    n = len(z['doc'])
    for key in FIELDS+['eligible','y','target','prefix_len','prefix_sha256','bonus']:
        check(len(z[key])==n,key)
    for key in ['h','u','final']:
        shape=(n,576) if key=='final' else (n,30,576)
        check(z[key].shape==shape and np.isfinite(z[key]).all(),key)
    for key in ['confidence','margin','entropy']:
        check(np.isfinite(z[key]).all() and (z[key]>=0).all(),key)
    check(np.all(z['confidence']<=1) and np.all(z['margin']<=z['confidence']),'probability')
    i=0
    for j,doc in enumerate(docs):
        seq=list(prompts[j])
        rnd=0
        while len(seq)<48 and seq[-1]!=0:
            prefix=seq.copy()
            rejected=False
            for step in range(1,min(4,48-len(seq))+1):
                c,t=int(z['candidate'][i]),int(z['target'][i])
                check(0<=c<49152 and 0<=t<49152, 'Vocabulary')
                check((z['doc'][i],z['round'][i],z['step'][i])==(doc,rnd,step),'Alignment')
                digest=sha256(np.asarray(prefix,dtype='<i8').tobytes()).hexdigest()
                check(z['prefix_len'][i]==len(prefix) and z['prefix_sha256'][i] in (digest,digest.encode()), 'Prefix')
                check(bool(z['eligible'][i])== (not rejected) and
                      bool(z['y'][i])==(not rejected and c==t),'Acceptance')
                if not rejected:
                    seq.append(t)
                rejected |= c!=t
                prefix.append(c)
                bonus=int(z['bonus'][i])
                last = step==4 or c==0 or len(prefix)==48
                if last and not rejected and c!=0 and len(seq)<48:
                    check(0<=bonus<49152,'Missing bonus')
                    seq.append(bonus)
                else:
                    check(bonus==-1,'Unexpected bonus')
                i+=1
                if last:
                    break
            rnd+=1
        np.testing.assert_array_equal(seq[32:]+[-1]*(48-len(seq)),z['reference'][j])
    check(i==n,'Unexpected proposals')


def capture(raw,roles):
    from . import prompts,trace
    from time import monotonic
    draft,target=model_paths(raw)
    for role in roles:
        docs,x=prompts.load(raw,role)
        folder=raw/'traces'/role
        folder.mkdir(parents=True,exist_ok=True)
        files={}
        for start in range(0,len(docs),32):
            t=monotonic()
            sl=slice(start,start+32)
            p=folder/f'{start:05}.npz'
            stamp=p.with_suffix('.sha256')
            if stamp.exists():
                check(sha(p)==stamp.read_text(),'Shard drift')
            else:
                check(not p.exists(),'Unsealed shard')
                tmp=folder/f'{start:05}.partial.npz'
                trace.generate(draft,target,docs[sl],x[sl],tmp)
                with np.load(tmp) as z:
                    arrays=dict(z)
                validate(arrays,docs[sl],x[sl])
                if role in ('smoke','fit','tune'):
                    print(role,start,'eligible/accepted',
                          [(int(((arrays['step']==k)&arrays['eligible']).sum()),
                            int(((arrays['step']==k)&arrays['y']).sum())) for k in range(1,5)],flush=True)
                del arrays
                tmp.rename(p)
                stamp.write_text(sha(p))
            files[p.name]=stamp.read_text()
            print(role,start,p.stat().st_size,round(monotonic()-t,2),flush=True)
        save(folder/'manifest.json',dict(files=files,role=role,documents=len(docs),
                                        prompts=sha(raw/'prompts.npz'),config=sha(raw/'config.yaml')))


def load(raw,role,small=False):
    """Only eligible rows. Keep reference IDs and rejected tails out of the design."""
    role=role.lower()
    smoke=raw.name=='smoke'
    if smoke:
        raw=raw.parent
    src='smoke' if smoke else role
    folder=raw/'traces'/src
    manifest=read(folder/'manifest.json')
    check(manifest['role']==src and manifest['config']==sha(raw/'config.yaml')
          and manifest['prompts']==sha(raw/'prompts.npz'),'Trace identity')
    with np.load(raw/'prompts.npz') as f:
        docs=f[src+'_doc']
    check(len(docs)==manifest['documents']==plan(raw)['counts'][src],'Count')
    check(len(manifest['files'])*32==len(docs),'Shard count')
    parts=[]
    keys=[k for k in FIELDS+['y'] if not small or k not in ('h','u','final')]
    for i,(name,digest) in enumerate(sorted(manifest['files'].items())):
        p=folder/name
        check(name==f'{32*i:05}.npz' and sha(p)==digest,'Trace hash')
        with np.load(p) as z:
            np.testing.assert_array_equal(docs[32*i:32*i+32],z['doc_ids'])
            valid=z['eligible'].astype(bool)
            if smoke:
                ix={'fit':slice(0,16),'tune':slice(16,24),'cal':slice(24,28),'eval':slice(28,32)}
                valid &= np.isin(z['doc'],docs[ix[role]])
            parts.append({k:z[k][valid] for k in keys})
    return {k:np.concatenate([x[k] for x in parts]) for k in keys}
