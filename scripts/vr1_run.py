"""VR1 manager. Use through workspace_views.py --after."""
import argparse
from datetime import datetime, timezone
import sys
import json
import os
import subprocess
import uuid
from pathlib import Path

import yaml

from minimal_cart_run import RUNS, ROOT, command, digest, now, save

PROTOCOL = "vr1-verification-reuse"
PLAN = Path("configs/framework") / (PROTOCOL + ".yaml")
SCRIPT = "scripts/slurm/vr1.sbatch"


def register(split):
    code = command("git", "rev-parse", "HEAD")
    if command("git", "branch", "--show-current") != "main" or command(
            "git", "ls-remote", "origin", "refs/heads/main").split()[0] != code:
        raise ValueError("Require published main")
    config = subprocess.check_output(["git", "show", code + ":" + str(PLAN)])
    plan = yaml.safe_load(config)
    assert digest(split.read_bytes()) == plan["split_lock"]
    archive = subprocess.check_output(["git", "archive", code, "src", "configs", "scripts",
                                       ".agents/skills/research-figures"])
    run = now().strftime("%Y%m%dt%H%M%Sz-") + str(uuid.uuid4())
    folder = Path("direction1") / PROTOCOL
    prior = [json.loads(p.read_text()) for p in (ROOT/folder).glob("*/metadata.json")]
    if any(m["status"]!="failed" or m["run_id"]!=plan.get("recovery_of") for m in prior):
        raise ValueError("Reconcile existing registration")
    raw, bundle = RUNS / folder / run, ROOT / folder / run
    for path in (bundle, raw):
        path.mkdir(parents=True)
        (path / "config.yaml").write_bytes(config)
    (bundle / "logs").mkdir()
    (raw / "splits.json").write_bytes(split.read_bytes())
    (raw / "code.tar").write_bytes(archive)
    record = dict(recovery_of=plan.get("recovery_of"),recovery_checkpoint=None,protocol=PROTOCOL, run_id=run, raw=str(raw), bundle=str(bundle),
                  git_commit=code, source_branch="main", snapshot=digest(archive),
                  tree=command("git", "rev-parse", "HEAD^{tree}"), config_sha256=digest(config),
                  spec_sha256=digest(subprocess.check_output(["git","show",code+":docs/"+PROTOCOL+".md"])),
                  seeds=plan["seeds"], registered_at_utc=now().isoformat(),
                  checkpoint_paths=[str(raw/str(i)/"heads") for i in plan["seeds"]],
                  trial_ledger=[str(raw/str(i)/"lock.json") for i in plan["seeds"]],
                  pilot_seed=plan["seeds"][0], split_lock=plan["split_lock"])
    (raw / "manifest.json").write_text(json.dumps(record, indent=2))
    save(dict(record, status="planned", jobs=[], slurm_job_ids=[], gpu_type=[], slurm_records=[]))
    print(bundle)


def account(meta):
    records = []
    for job in meta['jobs']:
        fields='JobID,Partition,State,ExitCode,Elapsed,NodeList,End'
        out=command('sacct','-nP','-j',job['id'].split('.')[0],'-o',fields)
        if job.get('step'):
            out='\n'.join(x for x in out.splitlines() if x.startswith(job['id']+'|'))
        else:
            out='\n'.join(x for x in out.splitlines() if '.' not in x.split('|')[0])
        records.extend(dict(zip(fields.split(','),s.split('|'),strict=True)) for s in out.splitlines())
    meta['slurm_records']=records
    return {r['JobID'] for r in records if r['State']=='COMPLETED' and r['ExitCode']=='0:0'}


def passed(meta,stage,idx,ok):
    return any(j['stage']==stage and idx in j['indices'] and
               j['id']+('_'+str(idx) if stage=='seed' and not j.get('step') else '') in ok for j in meta['jobs'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['register','status','smoke','seed','first','report','publish'])
    parser.add_argument('path',type=Path)
    parser.add_argument('--indices',default='0')
    parser.add_argument('--minutes',type=int,default=30)
    parser.add_argument('--step',action='store_true')
    parser.add_argument('--short',action='store_true')
    args=parser.parse_args()
    stage=args.stage
    if stage=='register':
        return register(args.path)
    bundle=args.path.resolve()
    meta=json.loads((bundle/'metadata.json').read_text())
    assert meta['protocol']==PROTOCOL and meta['bundle']==str(bundle)
    raw=Path(meta['raw'])
    assert meta['status']!='completed'
    cfg=yaml.safe_load((raw/'config.yaml').read_text())
    ok=account(meta)
    if stage=='status':
        print(meta['slurm_records'])
        return save(meta)
    assert command('git','rev-parse','HEAD')==meta['git_commit']
    assert digest((raw/'config.yaml').read_bytes())==meta['config_sha256']
    if stage=='publish':
        assert passed(meta,'report',0,ok) and (raw/'audit-pass.json').exists()
        meta.update(status='incomplete',rendered_at_utc=now().isoformat())
        save(meta)
        return subprocess.run(['python','scripts/publish_figures.py','direction1/'+PROTOCOL,
                              str(bundle),'--finalize'],check=True)
    indices=list(map(int,args.indices.split(',')))
    assert sorted(set(indices))==indices and set(indices)<=set(range(5))
    assert stage=='seed' or indices==[0]
    gate=json.loads((raw/'gate.json').read_text())
    assert gate['sha']==meta['git_commit'] and gate['tree']==meta['tree']
    assert gate['science']==gate['testing']=='PASS'
    meta['gate']=gate
    if stage!='smoke':
        assert passed(meta,'smoke',0,ok) and (raw/'pilot-pass.json').exists()
    if stage in ('report','first') or max(indices)>0:
        assert passed(meta,'seed',0,ok)
    if max(indices)>0:
        assert passed(meta,'first',0,ok) and 0 not in indices
    if stage=='report':
        assert all(passed(meta,'seed',i,ok) for i in range(5))
    for job in meta['jobs']:
        if job['stage']==stage and set(indices).intersection(job['indices']):
            for i in set(indices).intersection(job['indices']):
                jid=job['id']+('_'+str(i) if stage=='seed' and not job.get('step') else '')
                assert any(r['JobID']==jid and r['State'] in ('FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','PREEMPTED') for r in meta['slurm_records'])
    stop=datetime.fromisoformat(cfg['fit_stop' if stage in ('smoke','seed') else 'stop'])
    assert now().timestamp()+60*args.minutes<stop.timestamp()
    deadline=stop.astimezone().strftime('%Y-%m-%dT%H:%M:%S')
    part='mit_preemptable' if args.short else 'mit_normal'
    assert not args.short or args.minutes<=30
    if args.step:
        assert len(indices)==1
        tag=str(uuid.uuid4())
        step_file=raw/(tag+'.step')
        cmd=['srun','--overlap','--exact','-n1','-c3','--time='+str(args.minutes),
             '--job-name=vr1-'+stage,'--output='+str(bundle/'logs'/('%x-%J.log')),
             'bash',SCRIPT,str(raw),stage,meta['snapshot'],str(indices[0]),str(step_file)]
        proc=subprocess.Popen(cmd)
        import time
        while not step_file.exists() and proc.poll() is None:
            time.sleep(.2)
        job=step_file.read_text().strip()
        assert job.startswith(os.environ['SLURM_JOB_ID']+'.')
        meta['jobs'].append(dict(id=job,stage=stage,indices=indices,command=cmd,step=True,
                                 partition=command('squeue','-h','-j',os.environ['SLURM_JOB_ID'],'-o','%P')))
        meta['slurm_job_ids'].append(job)
        meta['status']='running'
        save(meta)
        print(job,flush=True)
        sys.exit(proc.wait())
    cmd=['sbatch','--parsable','-p',part,'-c','4', '--mem='+('24G' if stage=='seed' else '12G'),
         '--time='+str(args.minutes),'--deadline='+deadline,'--job-name=vr1-'+stage,
         '--output='+str(bundle/'logs/%x-%A_%a.log')]
    if stage=='seed':
        cmd+=['--array='+args.indices]
    cmd += [SCRIPT,str(raw),stage,meta['snapshot']]
    subprocess.run(['sbatch','--test-only',*cmd[1:]],check=True)
    job=command(*cmd).split(';')[0]
    meta['jobs'].append(dict(id=job,stage=stage,indices=indices,command=cmd,partition=part))
    meta['slurm_job_ids'].append(job)
    meta['status']='running'
    save(meta)
    print(job)


if __name__=='__main__':
    main()
