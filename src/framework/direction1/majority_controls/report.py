"""Paired STUDENT_VAL summaries. Separate experiment, deployment and domain checks."""
import csv
import json
import shutil
from collections import defaultdict

import numpy as np
from matplotlib.ticker import NullFormatter, FuncFormatter

from ..minimal_cart.report import STYLE, plt, require

STEMS = ['mlp-accuracy','mlp-agreement','mlp-nmse','cart-accuracy','cart-agreement',
         'forest-accuracy','forest-agreement','cost-accuracy','cost-agreement','minimum-a',
         'minimum-b','readouts-a','readouts-b','ceilings','floor','deep-accuracy','deep-agreement']
REPS = ['raw', 'l1', 'l2'] + [f'p{i}' for i in range(5)]
NAMES = ['RAW', 'Oracle L1', 'Oracle L2', 'Misaligned']
COLORS = ['#252525', '#0076AC', '#068154', '#CC5900']
LABELS = ['Ridge', 'Logistic', 'CART', 'Forest', 'MLP', '2 layers']
FAMS = [('ridge',), ('logistic',), ('depth','leaves'), ('rf',), ('mlp',), ('deep',)]
CRITERIA = dict(A=['99%', 'Exact'], B=['Behavioral', 'Strict'])
SCALED = {'accuracy','agreement','teacher_score','accuracy_ceiling','agreement_ceiling'}


def prepare(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['experiment'], r['rep'], r['family'], int(r['budget'])].append(r)
    for (e, rep, family, b), g in groups.items():
        g.sort(key=lambda r: int(r['replica']))
        require([int(r['replica']) for r in g] == list(range(5)), (e,rep,family,b))
        require([r['seed'] for r in g] == [r['seed'] for r in groups[e,'raw','ridge',0]],
                'Replica mismatch')
    return dict(groups)


def values(g, field):
    nums = np.array([float(r[field]) for r in g])
    require(np.isfinite(nums).all(), field)
    return nums * (100 if field in SCALED else 1)


def pair(g, field):
    a = values(g,field)
    return f'{a.mean():.4g} ± {a.std(ddof=1):.2g}'


def passed(r, criterion):
    if criterion == '99%':
        return float(r['accuracy']) >= .99
    if criterion == 'Exact':
        return float(r['accuracy']) == 1 and (r['rep'] not in ('l1','l2') or
                                              float(r['domain_accuracy']) == 1)
    if float(r['agreement']) < .99 or float(r['drop']) > .005 + 1e-14:
        return False
    return criterion == 'Behavioral' or (bool(r['nmse']) and float(r['nmse']) <= .01 + 1e-14)


def candidates(data, rep, i):
    return [g for (m,f,_),g in sorted(data.items()) if m == rep and f in FAMS[i]]


def size(g):
    f = g[0]['family']
    if f in ('depth','leaves','rf'):
        return values(g,'nodes').mean()
    return int(g[0]['hidden1']) if f in ('mlp','deep') else 0


def lock(data, rep, i, criterion):
    eligible = [g for g in candidates(data,rep,i) if sum(passed(r,criterion) for r in g) >= 4]
    return min(eligible, key=size, default=None)


def minimum(data, rep, i, criterion):
    if i == 1 and criterion == 'Strict':
        return 'N/A'
    g = lock(data,rep,i,criterion)
    if not g:
        return 'Unmet'
    n = sum(passed(r,criterion) for r in g)
    if i < 2:
        return f'{n}/5'
    label = f'{size(g):g}' + (' × 2' if i == 5 else '')
    return f'{label} ({n}/5)'


def table(data, exp, minima):
    panels = CRITERIA[exp] if minima else ['accuracy' if exp == 'A' else 'agreement']
    fig, axes = plt.subplots(len(panels),1,figsize=(16,5.8*len(panels)),squeeze=False)
    for ax, p in zip(axes.flat,panels):
        ax.axis('off')
        ax.set_title(p if minima else f'Highest mean {p} (%) ± sample SD',fontsize=20)
        cells, shades = [], []
        for j, rep in enumerate(REPS):
            row = [NAMES[j] if j<3 else f'Shuffle {j-3}']
            for i in range(6):
                if minima:
                    value = minimum(data,rep,i,p)
                else:
                    g = max(candidates(data,rep,i), key=lambda g: values(g,p).mean())
                    v = values(g,p)
                    avg = '<100' if v.mean()<100 and round(v.mean(),2)==100 else f'{v.mean():.2f}'
                    value = f'{avg} ± {v.std(ddof=1):.2g}'
                row.append(value)
            shades.append(['#eef2f5']+['#daf1e7' if minima and '/5' in x else 'white' for x in row[1:]])
            cells.append(row)
        obj = ax.table(cellText=cells,cellColours=shades,colLabels=['Input',*LABELS],
                       bbox=[0,0,1,.99],cellLoc='center')
        obj.auto_set_font_size(False)
        obj.set_fontsize(14)
        for (r,c),cell in obj.get_celld().items():
            cell.set_edgecolor('#c1cbd5')
            if not r:
                cell.set_facecolor('#d8e3eb')
            elif not c:
                cell.get_text().set_color(COLORS[min(3,r-1)])
    suffix = 'Mean tree nodes or hidden width (passes)' if minima else 'Validation comparison'
    fig.suptitle(f'{title(exp)} · {suffix}')
    fig.subplots_adjust(top=.90 if minima else .81,hspace=.19)
    return fig


def title(exp):
    return 'T2 A · True labels' if exp == 'A' else 'T2 B · Distillation'


def plot(data,exp,kind,y):
    panels = {
        'mlp':[('mlp','Widths 1–10'),('mlp','All widths')],
        'cart':[('depth','Depth sweep'),('leaves','Leaf sweep')],
        'forest':[('leaves','CART'),('rf','Random forest')],
        'cost':[('mlp','One hidden layer'),('leaves','CART · leaf sweep')],
        'deep':[('mlp','One hidden layer'),('deep','Two hidden layers')]
    }[kind]
    labels = {'accuracy':'Task accuracy (%)','agreement':'Teacher agreement (%)','nmse':'Teacher logit NMSE'}
    x = dict(mlp='budget',cart='nodes',forest='budget',cost='full_us',deep='macs')[kind]
    xlabel = dict(mlp='Hidden width',cart='Mean realized nodes',forest='Total leaf cap',
                  cost='End-to-end µs/example', deep='Readout MACs')[kind]
    fig,axes = plt.subplots(1,2,figsize=(15,7.3),sharey=True)
    axes[0].set_ylabel(labels[y])
    for j,(ax,(f,panel)) in enumerate(zip(axes,panels)):
        ax.set_title(panel)
        for i,(name,color,marker) in enumerate(zip(NAMES,COLORS,'os^D')):
            reps = [REPS[i]] if i<3 else REPS[3:]
            budgets = sorted({b for m,k,b in data if k==f and m==reps[0]},key=lambda b:b or np.inf)
            if kind=='forest':
                budgets = [b for b in budgets if b>=8]
            if kind=='mlp' and j==0:
                budgets = [b for b in budgets if b<=10]
            def aggregate(field):
                return np.array([np.mean([values(data[m,f,b],field) for m in reps],axis=0) for b in budgets])
            xs, ys = aggregate(x), aggregate(y)
            ax.errorbar(xs.mean(axis=1),ys.mean(axis=1),yerr=ys.std(axis=1,ddof=1),
                        color=color,label=name,marker=marker,markersize=5,elinewidth=1,
                        capsize=1.5,linestyle='none' if kind=='cost' else '-',linewidth=1.6)
        baseline = values(data['raw','ridge',0],'teacher_score').mean() if exp=='A' else (0 if y=='nmse' else 100)
        ax.axhline(baseline,label='Teacher',color='#8452a4',ls='--',lw=1.8)
        if kind=='cost':
            ax.axvline(np.mean([values(g,'teacher_us').mean() for (m,k,b),g in data.items()
                               if k==f]),color='#8452a4',ls=':',lw=1.8)
        if kind=='mlp':
            ax.set_xticks(range(1,11) if j==0 else [1,10,20,30,40,50,64])
        else:
            ax.set_xscale('log')
            if kind=='forest':
                ax.set_xticks([8,32,128,512,2048])
            else:
                lo,hi = ax.get_xlim()
                ticks = [t*10.**k for k in range(-6,9) for t in (1,2,5) if lo <= t*10.**k <= hi]
                if len(ticks)<3:
                    ticks = list(np.geomspace(lo,hi,4))
                ax.set_xticks(ticks[::max(1,(len(ticks)+4)//5)])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:.3g}" if v<1 else f"{v:.4g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(xlabel+(' (log)' if kind!='mlp' else ''))
    fig.suptitle(title(exp))
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5)
    fig.subplots_adjust(top=.80,bottom=.25,wspace=.26 if kind == 'cost' else .10)
    return fig


def info(data, floor):
    fields = [('nmse_floor','Teacher NMSE floor')] if floor else [
        ('accuracy_ceiling','Label accuracy (%)'),('agreement_ceiling','Teacher agreement (%)')]
    fig,axes = plt.subplots(1,len(fields),figsize=(14 if not floor else 10,6.5),squeeze=False)
    for ax,(field,label) in zip(axes.flat,fields):
        for i,m in enumerate(REPS):
            a = values(data[m,'ridge',0],field)
            ax.errorbar(a.mean(),i,xerr=a.std(ddof=1),color=COLORS[min(i,3)],fmt='o',capsize=5)
        ax.set_yticks(range(8),NAMES[:3]+[f'Shuffle {k}' for k in range(5)])
        ax.invert_yaxis()
        ax.set_xlabel(label)
    fig.suptitle('T2 · Empirical collision bounds on STUDENT_VAL')
    fig.tight_layout()
    return fig


def summary(exps):
    lines = ['# Recursive majority T2 on controlled features','',
             'Do correct triples leave a simpler nonlinear program than shuffled triples? '
             'A targets true labels. B targets two frozen teacher logits, with logistic regression '
             'as a teacher-decision diagnostic. Five paired replicas share the validation examples. '
             'Each shuffle is a fixed grouping shared across families and teachers. '
             'All selections reuse STUDENT_VAL. TEST and held-out challenges remain sealed.','',
             '## Smallest qualifying programs','',
             'At least four of five must pass together. A requires 99% label accuracy or, separately, '
             '100% validation accuracy with exhaustive agreement on the oracle domain where applicable. '
             'B requires 99% teacher agreement and at most 0.5 percentage points of accuracy loss. '
             'Strict also requires teacher-output NMSE ≤0.01. Logistic has no logit error criterion. '
             'Unmet covers only tested settings. Each row uses a common setting across replicas.','',
             'Tree entries give mean total nodes and networks give hidden width. Parentheses count passes. '
             'The cost column gives end-to-end µs/example for the qualifying single-layer MLP and CART, '
             'respectively. Dashes indicate no qualifying model. The extraction column lists gates, additions '
             'and comparisons, separate from floating-point MACs. Linear performance gives ridge and logistic '
             'mean accuracy in A or mean teacher agreement in B. See the figures for linear qualification.','']
    for exp,data in exps.items():
        root = data['raw','ridge',0]
        lines += [f'## {title(exp)}','',
                  f'Teacher accuracy {pair(root,"teacher_score")}% · {root[0]["teacher_params"]} parameters '
                  f'· {root[0]["teacher_macs"]} MACs · {pair(root,"teacher_us")} µs/example on RAW ridge hosts.','']
        for criterion in CRITERIA[exp]:
            lines += [f'### {criterion}','','| Representation | Bits | Extraction | Linear (%) | MLP | CART | Forest | Full µs (MLP / CART) |',
                      '|---|---|---|---|---|---|---|---|']
            for i,m in enumerate(REPS):
                label = NAMES[i] if i<3 else f'Shuffle {i-3}'
                r = data[m,'ridge',0][0]
                dim = 27 if i==0 else 3 if i==2 else 9
                metric = 'accuracy' if exp=='A' else 'agreement'
                linear = ' / '.join(f'{values(data[m,f,0],metric).mean():.3f}' for f in ('ridge','logistic'))
                cells = [minimum(data,m,k,criterion) for k in (4,2,3)]
                times = [pair(g,'full_us') if (g:=lock(data,m,k,criterion)) else '—' for k in (4,2)]
                lines.append(f'| {label} | {dim} | {r["majorities"]}, {r["additions"]}, {r["comparisons"]} '
                             f'| {linear} | {" | ".join(cells)} | {" / ".join(times)} |')
            lines.append('')
    lines += ['## Paired comparison at width six','',
              'Oracle L1 minus each comparison. Differences in rates use percentage points. '
              'Rows use the same seeds, width and hidden depth. Negative NMSE differences favor L1.','',
              '| Target | Metric | Versus RAW | Versus shuffled mean |','|---|---|---|---|']
    for exp,field in [('A','accuracy'),('B','agreement'),('B','nmse')]:
        def scores(m):
            return values(exps[exp][m,'mlp',6],field)
        differences = [scores('l1')-baseline for baseline in
                       (scores('raw'),np.mean([scores(m) for m in REPS[3:]],axis=0))]
        text = ' | '.join(f'{v.mean():.4g} ± {v.std(ddof=1):.2g}' for v in differences)
        lines.append(f'| {exp} | {field} | {text} |')
    lines += ['', '## Interpretation','',
              'Oracle L1 retains the true function but requires nonlinear computation. Summing three '
              'differences ReLU(s−1) − ReLU(s−2) and thresholding at 1.5 is exact on 512 vectors. '
              'This six-unit upper bound is a separate construction. Oracle L2 admits a linear threshold '
              'on three bits. Perfect oracle label retention does not guarantee teacher-logit sufficiency.','']
    a = exps['A']
    for family,label in [('mlp','Primary'),('rescue','Additional optimization')]:
        g = a.get(('l1',family,6))
        if g:
            lines += [f'{label}, width six on Oracle L1, reached {pair(g,"accuracy")}% on validation '
                      f'and solved the complete domain in {sum(float(r["domain_accuracy"])==1 for r in g)}/5 fits. '
                      f'Convergence flags were positive for {sum(r["converged"] in ("True","1") for r in g)}/5.','']
    lines += ['Reserve the nonlinear claim for successful programs whose tuned linear controls failed. '
              'A training miss on a realizable width leaves optimization unresolved. Compare full latency '
              'against both RAW and the teacher before claiming savings. See metrics.csv for each '
              'model’s parameter and operation counts, queried features, comparisons and paired timings.','',
              '## Figures','',
              'Points and ± show means and sample SD across five paired replicas. The orange series '
              'averages five shuffles within each replica before computing SD. Tables and collision bounds '
              'show each shuffle separately. Deterministic fits on common labels can repeat. '
              'Bars can extend beyond physical limits. Teacher lines show mean task accuracy, self-agreement '
              'or zero self-error. Dotted vertical lines show mean teacher time for the displayed family. '
              'Width curves include every integer from 1 to 64. CART includes unrestricted fits. '
              'The forest comparison uses finite caps shared with CART. Depth comparisons use MACs '
              'within matched single-layer budgets. Readout tables show descriptive maxima at a shared '
              'setting per family. They do not override qualification criteria. Collision bounds apply '
              'only to observed examples. The floor uses within-vector conditional means and FIT '
              'teacher-logit variance.','']
    return lines


def report(raw,bundle):
    out = bundle/'figures'
    out.mkdir(parents=True,exist_ok=True)
    if raw.resolve()!=bundle.resolve():
        shutil.copyfile(raw/'metrics.csv',bundle/'metrics.csv')
    with (bundle/'metrics.csv').open(newline='') as stream:
        groups = prepare(csv.DictReader(stream))
    exps = {e:{key[1:]:g for key,g in groups.items() if key[0]==e} for e in ('A','B')}
    lines = summary(exps)
    proof = json.loads((raw/'controls.json').read_text())
    checks = ['## Analytical checks','',
              f'{len(proof["l1_quartets"])} disjoint equal-midpoint quartets each force an affine '
              f'classification error. Oracle L1 affine accuracy is bounded above by '
              f'{100*proof["l1_uniform_affine_upper"]:.3f}% under uniform inputs and '
              f'{100*proof["l1_sample_affine_upper"]:.3f}% using validation multiplicities. '
              'The six-unit construction uses 60 dense MACs and 67 parameters with one score. '
              'Trained networks use two scores. Oracle L2 has an exact affine threshold at 1.5.','',
              '| Shuffle | Seed | Retained pairs / 27 | Correct triples (zero-based) |',
              '|---|---|---|---|']
    for m in REPS[3:]:
        p = proof['permutations'][m]
        checks.append(f'| {m[1:]} | {p["seed"]} | {p["aligned_pairs"]} | {p["correct_triples"] or "None"} |')
    lines[lines.index('## Figures'):lines.index('## Figures')] = checks + ['']
    for stem in STEMS:
        with plt.style.context(STYLE):
            if stem in ('ceilings','floor'):
                fig = info(exps['B'],stem=='floor')
            else:
                kind,y = stem.split('-')
                exp = 'A' if y in ('a','accuracy') else 'B'
                if kind in ('minimum','readouts'):
                    fig = table(exps[exp],exp,kind=='minimum')
                else:
                    fig = plot(exps[exp],exp,kind,y)
            for ext in ('png','pdf'):
                fig.savefig(out/f'{stem}.{ext}',dpi=300)
            plt.close(fig)
        lines += [f'![{stem}](figures/{stem}.png)',f'[PDF](figures/{stem}.pdf)','']
    (bundle/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
