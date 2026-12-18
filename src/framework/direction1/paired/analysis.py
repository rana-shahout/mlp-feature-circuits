"""Paired summaries. One independent display unit per encoder setting."""
import csv
from collections import defaultdict
from statistics import mean, stdev
import numpy as np
from scipy.stats import rankdata

LEARN = ('SAE','TC','JOINT')
LINEAR = ('ridge','logistic','native')
STATUS = ('LINEAR CRITERION UNMET','LINEARLY SOLVABLE','INCONCLUSIVE')
COMMON = {'mlp':'8','cart':'leaves-64','linear':'logistic'}


def gaps(widths):
    absent = sorted(set(range(1,65))-set(widths))
    runs = []
    for w in absent:
        if runs and runs[-1][-1]+1 == w:
            runs[-1].append(w)
        else:
            runs.append([w])
    return ','.join(str(a[0]) if len(a)==1 else f'{a[0]}-{a[-1]}' for a in runs)


def aggregate(rows):
    settings = defaultdict(list)
    for r in rows:
        keys = set()
        for v in r['results']:
            f = v['family']
            item = ('linear' if f in LINEAR else f,str(v['setting']))
            if item in keys or not 0 <= v['accuracy'] <= 1:
                raise ValueError(item)
            keys.add(item)
            settings[item].append(v)
    if any(len(g)!=5 for g in settings.values()):
        raise ValueError('Inconsistent common configurations')
    c = {k:rows[0][k] for k in ('method','width','k')}
    c.update(rows=rows, points={}, gate=round(4*c['k']/c['width']))
    for level in ['l1','l2']:
        for key in ['matched','distributed']:
            vals = [r[level][key] for r in rows]
            c[level+'_'+key] = mean(vals)
            c[level+'_'+key+'_sd'] = stdev(vals)
    for name in ('l0','dead','reconstruction_mse','converged'):
        c[name] = mean(float(r[name]) for r in rows) if rows[0][name] is not None else None
    for (f,s),g in settings.items():
        acc = [v['accuracy'] for v in g]
        valid = [v.get('converged',True) if f=='linear' else True for v in g]
        ok = [bool(t and a>=.99) for t,a in zip(valid,acc)]
        perfect = [bool(t and a==1 and v['exact']) for t,a,v in zip(valid,acc,g)]
        point = dict(f=f,s=s,avg=mean(acc),sd=stdev(acc),values=acc,ok=ok,
                     passes=sum(ok),exact=sum(perfect),valid=all(valid),results=g)
        if f=='cart':
            for field in ['nodes','depth']:
                point[field] = mean(v[field] for v in g)
                point[field+'_sd'] = stdev(v[field] for v in g)
        if f=='mlp':
            point['hidden'] = int(s)
        c['points'][f,s] = point
    lin = [p for p in c['points'].values() if p['f']=='linear']
    solved = any(p['passes']>=4 for p in lin)
    c['linear_status'] = STATUS[1 if solved else 0 if all(p['valid'] for p in lin) else 2]
    c['failures'] = [all(p['results'][j].get('converged',True) and not p['ok'][j] for p in lin)
                     for j in range(5)]
    for f,s in COMMON.items():
        p = c['points'][f,s]
        c[f+'_fixed'] = p['avg']
        c[f+'_fixed_sd'] = p['sd']
    for f,size in [('mlp','hidden'),('cart','nodes')]:
        ps = [p for p in c['points'].values() if p['f']==f]
        c[f+'_best_mean'] = max(p['avg'] for p in ps)
        for metric,suffix in [('passes',''),('exact','_exact')]:
            winners = [p for p in ps if p[metric]>=4]
            win = min(winners,key=lambda p:(p[size],p['s']),default=None)
            c[f+suffix] = win[size] if win else None
            c[f+suffix+'_point'] = win
            if f=='cart':
                c['depth_cap'+suffix] = min((int(p['s'].split('-')[1]) for p in winners
                                             if p['s'].startswith('depth-')),default=None)
    c['untested'] = gaps(p['hidden'] for p in c['points'].values() if p['f']=='mlp')
    return c


def summarize(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row['method'],row['width'],row['k']].append(row)
    if len(grouped)!=103 or len(records)!=515:
        raise ValueError('Incomplete representation grid')
    seeds = sorted({r['seed'] for r in records})
    cells = {}
    for key,rows in sorted(grouped.items()):
        rows.sort(key=lambda r:r['seed'])
        if len(seeds)!=5 or [r['seed'] for r in rows]!=seeds:
            raise ValueError('Seed pairing')
        cells[key] = aggregate(rows)
    for (m,d,k),c in cells.items():
        if m not in LEARN:
            continue
        ref = cells['Random' if k else 'Matched-'+m,d,k]
        for f,s in COMMON.items():
            delta = [a-b for a,b in zip(c['points'][f,s]['values'],ref['points'][f,s]['values'])]
            c[f+'_delta'] = mean(delta)
            c[f+'_delta_sd'] = stdev(delta)
    return cells


def metrics(cells,path):
    with path.open('w',newline='') as stream:
        writer = None
        for c in cells.values():
            summary = {k:v for k,v in c.items() if k not in ('rows','points','failures') and
                       not k.endswith(('_point','_delta','_delta_sd'))}
            for f in COMMON:
                for tail in ('_delta','_delta_sd'):
                    summary[f+tail] = c.get(f+tail)
            for f in ('mlp','cart'):
                win = c[f+'_point']
                summary[f+'_setting'] = win['s'] if win else 'UNMET'
                summary[f+'_on_failed'] = sum(a and b for a,b in zip(win['ok'],c['failures'])) if win else None
            for p in c['points'].values():
                for i,(r,v) in enumerate(zip(c['rows'],p['results'])):
                    row = dict(summary,seed=r['seed'],readout_seed=r.get('readout_seed'),
                               encoder_params=28*c['width'] if r.get('macs') else 0,
                               encoder_macs=r.get('macs'),encoder_additions=r.get('additions'),
                               encoder_comparisons=r.get('comparisons'),encoder_l0=r['l0'],
                               encoder_dead=r['dead'],encoder_converged=r['converged'],
                               failed_linear=c['failures'][i],linear_failures=sum(c['failures']),
                               family=v['family'],setting=p['s'],ok=p['ok'][i],mean=p['avg'],sd=p['sd'],
                               passes=p['passes'],perfect=p['exact'],
                               on_failed=sum(a and b for a,b in zip(p['ok'],c['failures'])),
                               node_mean=p.get('nodes'),node_sd=p.get('nodes_sd'),
                               depth_mean=p.get('depth'),depth_sd=p.get('depth_sd'))
                    for field in ('accuracy','screening','tune','exact','converged','domain_accuracy',
                                  'grid_converged','alpha','depth_cap','leaf_cap','leaves','params','macs','dead','nodes','depth','comparisons','distinct'):
                        row['readout_'+field] = v.get(field)
                    for level in ('l1','l2'):
                        for field in ('matched','distributed'):
                            row['seed_'+level+'_'+field] = r[level][field]
                    if writer is None:
                        writer = csv.DictWriter(stream,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)


def ranks(cells,feature,outcome,adjust=False):
    """Rank association conditional on width × gate indicators and linear accuracy."""
    g = [c for c in cells if c[feature] is not None and c[outcome] is not None and
         (not (adjust or feature=='linear_fixed') or c['points']['linear','logistic']['valid'])]
    n = len(g)
    if n<4:
        return f'— ({n})'
    xy = np.column_stack([rankdata([c[key] for c in g]) for key in (feature,outcome)])
    xy -= xy.mean(0)
    if adjust:
        codes = [(c['width'],c['k']) for c in g]
        controls = np.column_stack([rankdata([c['linear_fixed'] for c in g])] +
                                   [np.array([a==b for a in codes]) for b in sorted(set(codes))])
        if n-np.linalg.matrix_rank(controls)<3:
            return f'— ({n})'
        xy -= controls@np.linalg.lstsq(controls,xy,rcond=None)[0]
    if min(np.linalg.norm(xy,axis=0))<1e-7:
        return f'— ({n})'
    return f'{np.corrcoef(xy.T)[0,1]:.2f} ({n})'


def associations(cells):
    g = [c.copy() for c in cells.values() if c['method'] in LEARN and c['width']<512]
    for c in g:
        for f in ('mlp','cart'):
            c[f+'_met'] = int(c[f]!=None)
    outcomes = ['mlp','cart','mlp_fixed','cart_fixed','mlp_met','cart_met']
    text = ['## Exploratory rank associations','',
            'One mean per constrained learned configuration. Columns show Spearman coefficients (configuration counts). '
            'Minimum sizes use qualifiers only. Fixed accuracy and binary reliable success retain unmet settings. '
            'Dashes indicate insufficient residual variation or data. Encoder settings reuse seeds, gates and methods. '
            'These are descriptive, with no independent-sample significance tests or causal interpretation.','',
            '| Predictor | MLP width | CART nodes | MLP 8 | CART 64 leaves | MLP met | CART met |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for key in ('l1_matched','l2_matched','l1_distributed','l2_distributed','reconstruction_mse',
                'linear_fixed','width','l0','dead','converged','adjusted','adjusted nonlinear'):
        adj = key.startswith('adjusted')
        group = [c for c in g if c['linear_status']==STATUS[0]] if key.endswith('nonlinear') else g
        text.append('| '+key.replace('_',' ')+' | '+' | '.join(
            ranks(group,'l1_matched' if adj else key,y,adj) for y in outcomes)+' |')
    text += ['', 'Adjusted rows correlate residuals after regressing L1 and outcome ranks separately on '
             'width × gate indicators and ranked logistic task accuracy. The last row restricts to linear criterion unmet. '
             'Reconstruction uses SAE and JOINT only. Encoder convergence is the fraction meeting the Phase 3 heuristic.','']
    return text
