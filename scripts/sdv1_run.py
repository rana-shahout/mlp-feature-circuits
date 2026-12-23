"""SDV1 manager. Use through workspace_views.py --after."""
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

PROTOCOL = "sdv1-transformer-raw"
PLAN = Path("configs/framework") / (PROTOCOL + ".yaml")
SCRIPT = "scripts/slurm/sdv1.sbatch"


def register():
    code = command("git", "rev-parse", "HEAD")
    if command("git", "branch", "--show-current") != "main" or command(
            "git", "ls-remote", "origin", "refs/heads/main").split()[0] != code:
        raise ValueError("Require published main")
    config = subprocess.check_output(["git", "show", code + ":" + str(PLAN)])
    plan = yaml.safe_load(config)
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
    (raw / "code.tar").write_bytes(archive)
    record = dict(recovery_of=plan.get("recovery_of"),recovery_checkpoint=None,protocol=PROTOCOL, run_id=run, raw=str(raw), bundle=str(bundle),
                  git_commit=code, source_branch="main", snapshot=digest(archive),
                  tree=command("git", "rev-parse", "HEAD^{tree}"), config_sha256=digest(config),
                  spec_sha256=digest(subprocess.check_output(["git","show",code+":docs/"+PROTOCOL+".md"])),
                  seeds=plan["seeds"], registered_at_utc=now().isoformat(),
                  checkpoint_paths=[str(raw/"heads")], trial_ledger=str(raw/"lock.json"),traces=str(raw/"traces"), models=plan["models"], development=plan["development"])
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


STAGES=['prepare','smoke','development','fit','balance','held','measure','publish']


def extend(meta,raw):
    """Keep all initial evidence, append the separately reviewed pre-calibration round."""
    code=command("git","rev-parse","HEAD")
    assert command("git","ls-remote","origin","refs/heads/main").split()[0]==code
    assert not (raw/'traces'/'cal').exists() and not (raw/'traces'/'eval').exists()
    recipe=subprocess.check_output(["git","show",code+":configs/framework/sdv1-transformer-raw-r1.yaml"])
    assert yaml.safe_load(recipe)['source']==meta['git_commit']
    assert subprocess.check_output(['git','show',code+':'+str(PLAN)])==(raw/'config.yaml').read_bytes()
    gate=json.loads((raw/'gate-r1.json').read_text())
    tree=command("git","rev-parse",code+"^{tree}")
    assert gate['sha']==code and gate['tree']==tree and gate['science']==gate['testing']=='PASS'
    archive=subprocess.check_output(["git","archive",code,"src","configs","scripts",".agents/skills/research-figures"])
    for name,value in [('manifest-initial.json',(raw/'manifest.json').read_bytes()),
                       ('metadata-initial.json',json.dumps(meta,indent=2).encode()),
                       ('round1.yaml',recipe),('code-round1.tar',archive)]:
        with (raw/name).open('xb') as f:
            f.write(value)
    meta.update(initial_commit=meta['git_commit'],initial_gate=meta['gate'],gate=gate,git_commit=code,
                tree=tree,snapshot=digest(archive),round1_sha256=digest(recipe),
                spec_sha256=digest(subprocess.check_output(['git','show',code+':docs/'+PROTOCOL+'.md'])))
    meta['checkpoint_paths'].append(str(raw/'balanced'/'heads'))
    meta['round1_ledger']=str(raw/'balanced.json')
    for j in meta['jobs']:
        j['git_commit']=meta['initial_commit']
    (raw/'manifest.json').write_text(json.dumps(meta,indent=2))
    save(meta)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['register','status','extend',*STAGES])
    parser.add_argument('path',type=Path,nargs='?')
    parser.add_argument('--minutes',type=int,default=30)
    parser.add_argument('--step',action='store_true')
    parser.add_argument('--short',action='store_true')
    args=parser.parse_args()
    stage=args.stage
    if stage=='register':
        return register()
    bundle=args.path.resolve()
    meta=json.loads((bundle/'metadata.json').read_text())
    raw=Path(meta['raw'])
    assert meta['protocol']==PROTOCOL and meta['bundle']==str(bundle) and meta['status']!='completed'
    ok=account(meta)
    meta['gpu_type']=sorted({line.split(',')[0] for file in (bundle/'logs').glob('*.gpu')
                          for line in file.read_text().splitlines() if line.strip()})
    if stage=='status':
        save(meta)
        return print(meta['slurm_records'])
    if stage=='extend':
        assert all(any(j['stage']==s and j['id'] in ok for j in meta['jobs']) for s in STAGES[:4])
        assert not any(j['stage'] in STAGES[4:] for j in meta['jobs'])
        return extend(meta,raw)
    assert command('git','rev-parse','HEAD')==meta['git_commit']
    assert digest((raw/'config.yaml').read_bytes())==meta['config_sha256']
    assert all(any(j['stage']==s and j['id'] in ok for j in meta['jobs']) for s in STAGES[:STAGES.index(stage)])
    for j in meta['jobs']:
        if j['stage']==stage:
            assert any(r['JobID']==j['id'] and r['State'].split()[0] in ('FAILED','TIMEOUT','OUT_OF_MEMORY','CANCELLED','PREEMPTED','NODE_FAIL') for r in meta['slurm_records'])
    gate=json.loads((raw/('gate-r1.json' if 'round1_sha256' in meta else 'gate.json')).read_text())
    assert gate['sha']==meta['git_commit'] and gate['tree']==meta['tree']
    assert gate['science']==gate['testing']=='PASS'
    meta['gate']=gate
    if stage not in ['prepare','smoke']:
        assert json.loads((raw/'pilot.json').read_text())['verdict']=='PASS'
    if stage=='publish':
        assert json.loads((raw/'audit.json').read_text())['verdict']=='PASS'
        meta.update(status='incomplete',rendered_at_utc=now().isoformat())
        save(meta)
        return subprocess.run(['python','scripts/publish_figures.py','direction1/'+PROTOCOL,str(bundle),'--finalize'],check=True)
    gpu=stage in ('smoke','development','held')
    assert not args.short or args.minutes<=30
    part='mit_preemptable' if args.short else ('mit_normal_gpu' if gpu else 'mit_normal')
    cpus=8 if stage in ('fit','balance') else 4
    mem=48 if gpu or stage in ('balance','fit','measure') else 12
    opts=['-p',part,'-c',str(cpus),'--mem='+str(mem)+'G','--time='+str(args.minutes),
          '--job-name=sdv1-'+stage,'--output='+str(bundle/'logs/%x-%j.log')]
    if gpu:
        opts+=['--gres=gpu:1']
    params=[SCRIPT,str(raw),stage,meta['snapshot']]
    if stage in ('balance','held','measure'):
        assert 'round1_sha256' in meta
        params+=['0','','code-round1.tar']
    subprocess.run(['sbatch','--test-only',*opts,*params],check=True)
    indices=[0]
    assert not args.step or stage=='prepare'
    if args.step:
        assert len(indices)==1
        tag=str(uuid.uuid4())
        step_file=raw/(tag+'.step')
        cmd=['srun','--overlap','--exact','-n1','-c3','--time='+str(args.minutes),
             '--job-name=sdv1-'+stage,'--output='+str(bundle/'logs'/('%x-%J.log')),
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
    cmd=['sbatch','--parsable',*opts,*params]
    jid=command(*cmd).split(';')[0]
    meta['jobs'].append(dict(id=jid,stage=stage,step=False,partition=part,command=cmd))
    meta['slurm_job_ids'].append(jid)
    meta['status']='running'
    save(meta)
    print(jid,flush=True)


if __name__=='__main__':
    main()
