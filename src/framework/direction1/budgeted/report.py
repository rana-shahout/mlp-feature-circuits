"""Validation-only Phase 3 figures, with fixed gates and paired seeds."""
import csv
import json
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from ..minimal_cart.report import COLORS, STYLE, plt, require

STEMS = ['linear-width','linear-budget','native-fresh','l1-recovery','l2-recovery',
         'alignment','reconstruction','activity','dead-features','summary']
METHODS = ('Random', 'SAE', 'TC', 'JOINT')
PALETTE = {m: COLORS[m.lower()] for m in METHODS}
WIDTHS = (9, 11, 23, 34, 512)
GATES = ('ReLU', 'BatchTopK 25%', 'BatchTopK 50%', 'BatchTopK 75%')
MARKS = ('o', 's', '^', 'D')


def average(rows, key):
    values = [float(r[key]) for r in rows]
    require(np.isfinite(values).all(), key)
    return mean(values), stdev(values) if len(rows) > 1 else 0.


def panels(title, ylabel, xlabel, labels, budget=False, note=''):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharey=True)
    fig.subplots_adjust(hspace=.52, wspace=.1, top=.86, bottom=.27 if len(labels)>4 else .21, left=.09, right=.98)
    fig.suptitle(title, y=.985)
    for gate, ax in enumerate(axes.flat):
        ax.set_title(GATES[gate])
        ax.axvspan(3.5, 4.5, color='#edf0f6', zorder=-5)
        ax.set_xticks(range(5), [str(27*d if budget else d) for d in WIDTHS])
        ax.set_xlim(-.5, 4.5)
        ax.set_xlabel(xlabel)
    fig.supylabel(ylabel, x=.015, fontsize=22)
    handles = [Line2D([], [], color=c, marker=m, label=name, ls='none')
               for name, m, c in labels]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.53,.075),
               ncol=3 if len(labels)>4 else len(labels))
    fig.text(.53,.045,note,ha='center',fontsize=16)
    fig.text(.53,.012,'Mean ± sample SD across five seeds    ·    × includes fallback    ·    shaded column is diagnostic',
             ha='center',fontsize=16)
    return fig, axes


def point(ax, x, rows, key, marker, color):
    avg, sd = average(rows, key)
    ax.errorbar(x, 100*avg, yerr=100*sd, color=color, marker=marker,
                capsize=3, elinewidth=1.3, ms=9)
    if any(r['fallback'] for r in rows):
        ax.plot(x, 100*avg, 'x', ms=15, color='#111111', mew=1.6)


def sweep(data, refs, key, title, ylabel, budget=False):
    labels = [(m, marker, PALETTE[m]) for m, marker in zip(METHODS, MARKS)]
    note = '   ·   '.join(f'{m} {100*average(refs[m],key)[0]:.2f}%' for m in ('RAW','L1','L2'))
    if key == 'dead':
        note = 'A feature is dead here if it never activates on the assessment split.'
    fig, axes = panels(title, ylabel, 'Encoder MACs (gate excluded)' if budget else 'Width',
                       labels, budget, note)
    for gate, ax in enumerate(axes.flat):
        for i, (m, marker, color) in enumerate(labels):
            for j, d in enumerate(WIDTHS):
                point(ax, j+.16*(i-1.5), data[m,d,gate], key, marker, color)
        if key in ('ridge','logistic','fresh'):
            ax.axhline(99, ls='--', color='black', lw=1.2)
    return fig


def native(data):
    labels = [(f'{m} {route}', mark, PALETTE[m]) for m in ('TC','JOINT')
              for route, mark in (('native','o'),('logistic','^'),('ridge','s'))]
    fig, axes = panels('Native task heads and new affine fits', 'Accuracy (%)', 'Width',
                       labels, note='Only TC and JOINT train task heads.')
    for gate, ax in enumerate(axes.flat):
        for i, (label, mark, color) in enumerate(labels):
            m, route = label.split()
            for j,d in enumerate(WIDTHS):
                point(ax, j+.125*(i-2.5), data[m,d,gate], route, mark, color)
        ax.axhline(99, ls='--', color='#444444', lw=1.2)
    return fig


def alignment(data):
    fig, axes = plt.subplots(4,2,figsize=(16,14),width_ratios=(9,23),layout='constrained')
    for i,m in enumerate(METHODS):
        for j,d in enumerate((9,23)):
            ax = axes[i,j]
            r = data[m,d,2][0]
            corr = np.asarray(r['correlation'],dtype=float)
            require(corr.shape == (d,12), 'Alignment shape')
            ax.grid(False)
            art = ax.imshow(np.abs(corr.T),vmin=0,vmax=1,cmap='viridis',aspect='auto')
            ax.axhline(8.5,color='white',lw=1.6)
            ax.set_yticks([4,10],['L1','L2'])
            ax.set_xticks(range(0,d,2),range(1,d+1,2))
            if i == 0:
                ax.set_title(f'Width {d}')
            if not j:
                ax.set_ylabel(m,color=PALETTE[m])
    fig.colorbar(art,ax=axes,label='Absolute Pearson correlation',shrink=.72)
    fig.suptitle(f'Oracle alignment   ·   BatchTopK 50%   ·   seed {r["seed"]}')
    fig.supxlabel('Feature index in the frozen encoder')
    return fig


def scatter(data, activity):
    fig, axes = plt.subplots(1,2,figsize=(16,7),sharey=True)
    fig.subplots_adjust(bottom=.26,wspace=.1,top=.81)
    methods = METHODS if activity else ('SAE','JOINT')
    for i,ax in enumerate(axes):
        ax.set_title('Constrained widths' if not i else 'Width 512 diagnostic')
        for m in methods:
            for j,d in enumerate(WIDTHS):
                if (d == 512) != bool(i):
                    continue
                for gate in range(int(activity),4):
                    rows = data[m,d,gate]
                    x,dx = average(rows,'target_rate' if activity else 'reconstruction_mse')
                    y,dy = average(rows,'rate' if activity else 'matched_l1')
                    ax.errorbar(x,100*y,xerr=dx,yerr=100*dy,color=PALETTE[m],
                                marker=MARKS[gate],elinewidth=1,alpha=.82,ms=8)
                    if any(r['fallback'] for r in rows):
                        ax.plot(x,100*y,'x',ms=14,color='black')
        if activity:
            ax.plot([15,85],[15,85],'--',color='#303030')
        ax.set_xlabel('Requested activity (%)' if activity else 'Input reconstruction MSE')
        ax.locator_params(axis='x', nbins=5)
    axes[0].set_ylabel('Achieved activity (%)' if activity else 'L1 matched accuracy (%)')
    fig.suptitle('Deployment activity' if activity else 'Reconstruction and single-feature recovery')
    handles = [Line2D([],[],color=PALETTE[m],label=m) for m in methods]
    handles += [Line2D([],[],color='black',marker=MARKS[g],ls='none',label=GATES[g].split()[-1])
                for g in range(int(activity),4)]
    fig.legend(handles=handles,loc='lower center',ncol=len(handles),columnspacing=1,fontsize=16)
    return fig


STATUS = ('LINEAR CRITERION UNMET', 'INCONCLUSIVE', 'LINEARLY SOLVABLE')


def summary(data):
    fig,axes = plt.subplots(1,2,figsize=(16,11),sharey=True)
    fig.subplots_adjust(wspace=.1,left=.2,right=.98,top=.87,bottom=.12)
    labels = [(m,g) for m in METHODS for g in range(4)]
    for ix,ax in enumerate(axes):
        ax.set_title(('Linear sufficiency','Matched L1 accuracy (%)')[ix])
        values = np.zeros((len(labels),5))
        ax.grid(False)
        for i,(m,g) in enumerate(labels):
            for j,d in enumerate(WIDTHS):
                rows = data[m,d,g]
                code = STATUS.index(rows[0]['linear_status'])
                val = average(rows,'matched_l1')[0]
                values[i,j] = val if ix else code
                label = f'{val*100:.1f}' if ix else ('Unmet','?','Yes')[code]
                if any(r['fallback'] for r in rows):
                    label += '*'
                ax.text(j,i,label,ha='center',va='center',fontsize=15,
                        color='white' if (val>.79 if ix else code==2) else '#121212')
        if ix:
            ax.imshow(values,cmap='Blues',vmin=.45,vmax=1,aspect='auto')
        else:
            ax.imshow(values,cmap=ListedColormap(['#e0e5ec','#ffcf69','#076955']),
                      vmin=0,vmax=2,aspect='auto')
        ax.set_xticks(range(5),WIDTHS)
        ax.set_yticks(range(16),[f'{m}  {GATES[g].split()[-1]}' for m,g in labels])
        ax.set_xlabel('Encoder width')
        ax.axvline(3.5,color='black',lw=1.6)
        for y in (3.5,7.5,11.5):
            ax.axhline(y,color='black',lw=1.2)
    fig.suptitle('Task accuracy criterion and oracle recovery')
    fig.text(.54,.02,'? inconclusive   ·   * includes fallback   ·   width 512 diagnostic only',ha='center')
    return fig


def prepare(records):
    data,refs = defaultdict(list),defaultdict(list)
    for r in records:
        m,d,k = r['method'],r['width'],r['k']
        r['matched_l1'],r['matched_l2'] = r['l1']['matched'],r['l2']['matched']
        r['rate'] = r['l0']/d
        r['target_rate'] = 100*k/d
        if m in METHODS:
            gate = [(d*g+2)//4 for g in range(4)].index(k)
            require(r['macs']==27*d, 'MAC mismatch')
            data[m,d,gate].append(r)
        else:
            refs[m].append(r)
    require(len(data)==80 and all(m in refs for m in ('RAW','L1','L2')), 'Missing conditions')
    seeds = None
    for key,rows in data.items():
        rows.sort(key=lambda r:r['seed'])
        ids = tuple(r['seed'] for r in rows)
        seeds = seeds or ids
        require(len(set(ids))==len(ids)==5 and ids==seeds, 'Seed mismatch')
        require(len({r['linear_status'] for r in rows})==1, 'Status mismatch')
    return data,refs


def metrics(path, data, refs):
    rows = []
    for cell in list(data.values())+list(refs.values()):
        for r in cell:
            m = r['method']
            supervision = {'SAE':'input','TC':'label','JOINT':'input+label',
                           'Random':'none'}.get(m,'fixed control')
            fields = ('method','width','k','seed','macs','l0','dead','eligible','fallback',
                      'converged','reconstruction_mse','native','ridge','logistic','fresh','fresh_route',
                      'linear_ok','linear_status','ceiling','matched_l1','matched_l2')
            row = dict(supervision=supervision, **{f:r.get(f) for f in fields})
            for level in ('l1','l2'):
                row.update({level+'_'+k:v for k,v in r[level].items() if isinstance(v,(float,int))})
            for f in ('l0','dead','reconstruction_mse','native','ridge','logistic','fresh',
                      'matched_l1','matched_l2'):
                row[f+'_mean'],row[f+'_sd'] = average(cell,f) if r[f] is not None else (None,None)
            rows.append(row)
    with path.open('w',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(raw, bundle):
    data,refs = prepare(json.loads((raw/'records.json').read_text()))
    out = bundle/'figures'
    out.mkdir(parents=True,exist_ok=True)
    metrics(bundle/'metrics.csv',data,refs)
    lines = ['# Budgeted encoders on Recursive Majority T2','',
             'Can a single affine encoder and gate retain useful intermediate concepts within a fixed budget? '
             'Random features are frozen. SAE reconstructs inputs. TC predicts true labels. JOINT does both. '
             'No teacher outputs enter training. The reference teacher uses 1,247 dense MACs. '
             'Width 512 is an unrestricted diagnostic. TEST and challenges stayed sealed.','',
             'Encoder fitting uses TRAIN and checkpoint selection uses SELECT. Fresh affine heads use FIT '
             'with regularization and route selection on TUNE. Results use WIDTH. '
             'Reliable linear success requires one route reaching 99% on four of five seeds. '
             'Including fallback and inconclusive fits in descriptive figures preserves the entire sweep. '
             'Use [the full table](metrics.csv) for individual eligibility, activity, supervision, '
             'reconstruction, route scores, oracle measures and repeated five-seed summary statistics. '
             'Rates in the CSV are fractions, with blank entries for unavailable measurements.','',
             '## Constrained widths','',
             '| Method | Eligible fits | Fallback fits | Mean active (%) | Linear successes | Unmet | Inconclusive |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        cells = [cell for (name,d,g),cell in data.items() if name==m and d<512]
        rows = sum(cells,[])
        status = [c[0]['linear_status'] for c in cells]
        lines.append(f"| {m} | {sum(r['eligible'] for r in rows)}/80 | {sum(r['fallback'] for r in rows)}/80 | "
                     f"{100*average(rows,'rate')[0]:.1f} | {status.count(STATUS[2])}/16 | "
                     f"{status.count(STATUS[0])}/16 | {status.count(STATUS[1])}/16 |")
    lines += ['', 'Each of 16 settings contributes equally. Activity is the mean nonzero fraction. '
              'Linearly solvable settings cannot support the nonlinear simplification claim. Failure alone cannot establish '
              'feature quality. Recovery indicates association and need not establish mechanism. '
              'Review the constrained settings against matched random controls before drawing conclusions '
              'about intermediate structure. No end-to-end costs or nonlinear programs were evaluated.','',
              '## Fixed references','','| Representation | Fresh linear accuracy (%) | Empirical collision ceiling (%) |',
              '|---|---:|---:|']
    for m,rows in sorted(refs.items()):
        lines.append(f"| {m} | {100*average(rows,'fresh')[0]:.3f} | {100*average(rows,'ceiling')[0]:.3f} |")
    lines += ['', 'Discrete collisions bound performance only on these examples. Exact collisions of continuous '
              'codes do not measure useful information preservation.','',
              '## Figures','',
              'Points show five-seed means ± sample SD unless stated. Error bars can extend beyond physical bounds. '
              'Horizontal offsets separate methods. Dashed horizontal lines indicate 99%. '
              'Percentages on gates denote nominal activity before rounding.','']
    charts = [
        (sweep,(data,refs,'logistic','Fresh logistic regression','Accuracy (%)'),
         'Ground-truth accuracy against width. Fixed references use the same fresh logistic route.'),
        (sweep,(data,refs,'ridge','Fresh ridge regression','Accuracy (%)',True),
         'Each encoder uses 27 MACs per feature before gate and selection operations.'),
        (native,(data,), 'Native task decoders and fresh affine classifiers share a frozen representation.'),
        (sweep,(data,refs,'matched_l1','Oracle L1 recovery','Matched accuracy (%)'),
         'Mean over nine L1 bits after one-to-one matching. The three-dimensional L2 control can match only three bits.'),
        (sweep,(data,refs,'matched_l2','Oracle L2 recovery','Matched accuracy (%)'),
         'Mean over three L2 bits. Thresholds and polarity use FIT. Matching maximizes TUNE accuracy.'),
        (alignment,(data,), 'One prespecified example per method using the lowest seed. Nine L1 rows above three L2 rows. Constant columns score zero.'),
        (scatter,(data,False), 'One point per setting with a reconstruction head. Crosses flag any fallback. Symbols encode nominal gate targets.'),
        (scatter,(data,True), 'Mean nonzero fraction against rounded K divided by width. Diagonal denotes perfect calibration. Crosses flag any fallback. Overlap is possible.'),
        (sweep,(data,refs,'dead','Inactive features','Dead features (%)'),
         'Dead fraction is the proportion of columns never active on WIDTH.'),
        (summary,(data,), 'Linear status uses the frozen decision rule. Right cells show paired means. The table contains per-seed values and dispersions.')]
    for stem,(draw,args,caption) in zip(STEMS,charts,strict=True):
        with plt.style.context(STYLE):
            fig = draw(*args)
            for ext in ('png','pdf'):
                fig.savefig(out/f'{stem}.{ext}',dpi=300)
            plt.close(fig)
        lines += [f'![{stem}](figures/{stem}.png)',f'[PDF](figures/{stem}.pdf) · {caption}','']
    (bundle/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
