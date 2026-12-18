"""Synchronous, device-resident FP32 eager inference, including classification."""
import os
import platform
import time
import numpy as np
import torch
from torch.nn.functional import linear

from ..artifacts import save_json
from ..minimal_teachers.data import require
from . import replay,controls


def scratch(rows,device,x,y):
    for v in rows:
        d,k,w = (v[t] for t in ('d','k','width'))
        encoder,readout = controls.load(v)
        z = encoder(x)
        ref = readout(z)
        require(float(np.mean(ref.argmax(1).numpy()==y))==v['accuracy'],'Deployment score drift')
        row = dict(model=f'E{d}K{k}W{w}',linear_miss=None,native=None,ridge=None,
                   logistic=None,**replay.accounting(d,k,w),
                   **{t:v[t] for t in ('seed','readout_seed','accuracy','l0','steps',
                                       'examples','seconds','fallback','threshold')})
        a,b,c,e,f,g = [torch.tensor(q,device=device) for q in v['encoder']+v['weights']]
        def encode(x,a=a,b=b,k=k,cut=v['threshold']):
            t = linear(x-.5,a,b)
            return torch.threshold(t,cut,0.) if k else t.relu()
        def head(z,c=c,e=e,f=f,g=g):
            return linear(linear(z,c,e).relu(),f,g)
        yield row,encode,head,z,ref


def measure(fn,sync,pilot):
    for _ in range(2 if pilot else 20):
        fn()
    sync()
    elapsed = []
    for _ in range(5 if pilot else 100):
        start = time.perf_counter_ns()
        fn()
        sync()
        elapsed.append(time.perf_counter_ns()-start)
    lo,mid,hi = np.percentile(elapsed,[25,50,75])/1000
    return dict(median_us=float(mid),q25_us=float(lo),q75_us=float(hi),samples_ns=elapsed)


@torch.inference_mode()
def run(raw,device,control_rows,pilot=False):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    gpu = device=='cuda'
    sync = torch.cuda.synchronize if gpu else lambda:None
    hardware = torch.cuda.get_device_name() if gpu else next(
        (l.strip() for l in open('/proc/cpuinfo') if l.startswith('model name')),platform.machine())
    x,y = replay.p.final()
    x = torch.from_numpy(x)
    inputs = x.to(device)
    models = list(replay.histories(device,pilot))+list(scratch(control_rows,device,x,y))
    np.random.default_rng(61533).shuffle(models)
    times = []
    for row,encoder,head,z,ref in models:
        def read(t):
            return head(t).argmax(1)
        full = read if encoder is None else lambda t:read(encoder(t))
        actual = inputs if encoder is None else encoder(inputs)
        scores = head(actual).cpu()
        mismatches = int((scores.argmax(1)!=ref.argmax(1)).sum())
        row.update(max_score_delta=float((scores-ref).abs().max()),prediction_changes=mismatches,
                   gate_changes=0 if z is None else int(((actual.cpu()>0)!=(z>0)).sum()),
                   max_feature_delta=0. if z is None else float((actual.cpu()-z).abs().max()))
        print(device,row['model'],row['seed'],mismatches,row['gate_changes'],flush=True)
        require(torch.isfinite(scores).all() and not mismatches,'Canonical prediction mismatch')
        for b in (1,32,256,1024):
            t = inputs[:b]
            require(torch.equal(full(t).cpu(),ref[:b].argmax(1)),'Batch prediction drift')
            feats = actual[:b] if encoder is None else encoder(t)
            parts = dict(full=lambda:full(t),readout=lambda:read(feats))
            if encoder is not None:
                parts['encoder'] = lambda:encoder(t)
            for component,fn in parts.items():
                stats = measure(fn,sync,pilot)
                times.append(dict(model=row['model'],seed=row['seed'],batch=b,device=device,
                                  component=component,throughput=b*1e6/stats['median_us'],
                                  hardware=hardware,host=platform.node(),torch=str(torch.__version__),
                                  job=os.getenv('SLURM_JOB_ID'),**stats))
    prefix = ('pilot-' if pilot else '')+('gpu' if gpu else 'cpu')
    save_json(raw/(prefix+'-models.json'),[a[0] for a in models])
    save_json(raw/(prefix+'-bench.json'),times)
