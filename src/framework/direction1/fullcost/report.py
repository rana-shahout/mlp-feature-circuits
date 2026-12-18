"""Report locked T2 STUDENT_VAL operating points and paired measurements."""
import csv
import json
from statistics import mean, stdev

from ..minimal_cart.report import plt, STYLE, COLORS

STEMS = ['accuracy-macs','breakdown','matched-raw','end-to-end','latency','parameters']
GROUPS = [('TC23K17','RAW24','E23K0W3','E23K17W3'),
          ('TC23Dense','RAW28','E23K0W8'),
          ('JOINT34K26','RAW44','E34K0W10','E34K26W10')]
NAMES = dict(zip([m for group in GROUPS for m in group]+['Teacher','RAW47'], [
    'TC 23 K17 → 3','RAW 24','Joint fit 23 → 3','Joint fit 23 K17 → 3',
    'TC 23 dense → 8','RAW 28','Joint fit 23 → 8',
    'JOINT 34 K26 → 10','RAW 44','Joint fit 34 → 10','Joint fit 34 K26 → 10',
    'Teacher 43','RAW 47'], strict=True))
SEEDS = [91201,91207,91213,91219,91229]
BATCHES = [1,32,256,1024]
DEVICES = ('cpu','cuda')
FOCUS = [g[0] for g in GROUPS]
REFS = ['RAW28','Teacher']


def color(m):
    if m.startswith('E'):
        return '#147ba6' if 'K0W' in m else '#00806c'
    if m in FOCUS:
        return COLORS['joint' if m.startswith('J') else 'tc']
    return '#747b8f' if m=='Teacher' else COLORS['raw']


def check(rows, timings):
    data = {(r['model'],r['seed']):r for r in rows}
    if len(data)!=len(rows) or set(data)!={(m,s) for m in NAMES for s in SEEDS}:
        raise ValueError('Incomplete model pairing')
    times = {(r['model'],r['seed'],r['device'],r['batch'],r['component']):r['median_us']
             for r in timings}
    if len(times)!=len(timings) or any(v<=0 for v in times.values()):
        raise ValueError('Duplicate or invalid timing')
    for m,s in data:
        r = data[m,s]
        if not 0<=r['accuracy']<=1 or r['encoder_macs']+r['readout_macs']!=r['macs']:
            raise ValueError('Accuracy or MAC identity')
        for device in DEVICES:
            for b in BATCHES:
                if (m,s,device,b,'full') not in times:
                    raise ValueError('Missing timing')
    for g in GROUPS:
        for s in SEEDS:
            r = data[g[0],s]
            if (r['macs']//29!=data[g[1],s]['width'] or
                    any(r['macs']!=data[m,s]['macs'] for m in g[2:])):
                raise ValueError('Unmatched budgets')
    return {m:[data[m,s] for s in SEEDS] for m in NAMES},times


def pct(group):
    return [100*r['accuracy'] for r in group]


def passes(group):
    return sum(r['accuracy']>=.99 for r in group)


def fmt(values):
    return f'{mean(values):.3f} ± {stdev(values):.3f}'


def delta(a,b):
    return fmt([x-y for x,y in zip(a,b,strict=True)])


def costs(data,key):
    fig,(left,right) = plt.subplots(1,2,figsize=(15,9),sharey=True)
    models = sorted(data,key=lambda m:data[m][0][key])
    for i,m in enumerate(models):
        value = data[m][0][key]
        c = color(m)
        left.barh(i,value,height=.55,color=c)
        left.text(value+15,i,str(value),va='center',fontsize=16)
        a = pct(data[m])
        right.errorbar(mean(a),i,xerr=stdev(a),color=c,fmt='o',ms=10,
                       mfc=c if passes(data[m])>=4 else 'white',mew=2)
    left.set_xlim(0,1.18*max(r[0][key] for r in data.values()))
    left.set_yticks(range(len(models)),[NAMES[m] for m in models])
    left.invert_yaxis()
    left.set_xlabel('Dense MACs per input' if key=='macs' else 'Deployed parameters')
    right.set_xlabel('Validation accuracy (%)')
    right.axvline(99,color='gray',ls='--')
    right.set_title('Filled if ≥99% on ≥4 seeds')
    left.set_title('Complete model')
    return fig


def breakdown(data):
    fig,ax = plt.subplots(figsize=(13,6))
    models = FOCUS+REFS
    for i,m in enumerate(models):
        r = data[m][0]
        x = r['encoder_macs']
        ax.barh(i,x,color='#3979a5',height=.6,label='Encoder' if not i else None)
        ax.barh(i,r['readout_macs'],left=x,color='#d88526',height=.6,
                label='Readout or direct model' if not i else None)
        ax.text(r['macs']+16,i,str(r['macs']),va='center')
    ax.set_yticks(range(len(models)),[NAMES[m] for m in models])
    ax.set_xlim(0,1450)
    ax.invert_yaxis()
    ax.set_xlabel('Dense MACs per input')
    ax.set_title('Every encoder row contributes to extraction cost')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2)
    return fig


def paired(data,raw):
    fig,axes = plt.subplots(1,3,figsize=(16,7),sharey=True)
    for ax,g in zip(axes,GROUPS):
        models = g[:2] if raw else (g[0],*g[2:])
        labels = ['Frozen',NAMES[g[1]]] if raw else ['Frozen','Dense','Gated'][:len(models)]
        ax.axhline(99,color='gray',ls='--',lw=1.4)
        for j in range(5):
            ax.plot([i+(j-2)*.047 for i in range(len(models))],
                    [pct(data[m])[j] for m in models],color='#88919a',marker='o',
                    lw=1.1,alpha=.85,ms=6)
        for i,m in enumerate(models):
            a = pct(data[m])
            ax.errorbar(i,mean(a),yerr=stdev(a),color=color(m),fmt='D',ms=10,mew=2,
                        mfc=color(m) if passes(data[m])>=4 else 'white')
        ax.set_title(NAMES[g[0]])
        ax.set_xticks(range(len(models)),[f'{l}\n{passes(data[m])}/5' for l,m in zip(labels,models)])
        ax.set_xlim(-.38,len(models)-.62)
    axes[0].set_ylabel('Validation accuracy (%)')
    fig.text(.5,-.08,'Paired seeds in gray   ·   Diamonds show mean ± SD   ·   Counts at ≥99%',ha='center')
    return fig


def latency(times):
    fig,axes = plt.subplots(1,2,figsize=(16,7))
    for ax,device in zip(axes,DEVICES):
        for m,line,mark in zip(FOCUS+REFS,['-','--','-.','-',':'],'os^Dv'):
            samples = [[times[m,s,device,b,'full'] for s in SEEDS] for b in BATCHES]
            ax.errorbar(range(4),[mean(v) for v in samples],yerr=[stdev(v) for v in samples],
                        label=NAMES[m] if ax==axes[0] else None,color=color(m),ls=line,marker=mark)
        ax.set_xticks(range(4),BATCHES)
        ax.set_title('CPU' if device=='cpu' else 'GPU')
        ax.set_xlabel('Batch size')
    axes[0].set_ylabel('Full latency (µs per batch)')
    fig.subplots_adjust(bottom=.34)
    fig.legend(loc='lower center',ncol=3)
    return fig


def write_csv(bundle,rows,timings):
    items = [dict(r,kind='model') for r in rows]+[dict(r,kind='timing') for r in timings]
    columns = ['kind','model','seed']
    columns += sorted(set().union(*(r.keys() for r in items))-set(columns))
    with (bundle/'metrics.csv').open('w',newline='') as fh:
        writer = csv.DictWriter(fh,columns)
        writer.writeheader()
        for r in sorted(items,key=lambda row:tuple(str(row.get(c,'')) for c in columns)):
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v
                             for k,v in r.items()})


def summary(data,times):
    lines = ['# Recursive majority T2 · Full inference cost','',
        'Do smaller frozen readouts save work once we include feature extraction? '
        'Only TC 23 K17 with width 3 beats the qualifying RAW 28 dense arithmetic budget. '
        'Its 696 MACs save 116 (14.29%) against RAW 28 and 551 (44.19%) against the teacher. '
        'Dense TC saves 426 MACs against the teacher but exceeds RAW 28 by 9. '
        'JOINT adds 31 against the teacher and 466 against RAW 28.','',
        'TC learned from task labels. JOINT also reconstructed the input. K denotes the target '
        'number of active features. Joint fit denotes end-to-end classification with both hidden '
        'layers trainable. No K means dense ReLU. RAW uses a single hidden layer. '
        'The historical teacher is a selected reference with a different optimization history. '
        'Teacher seed slots are historical. Differences against this reference use index order without seed matching. Its replay cannot establish scratch reliability under this protocol.','',
        '## Five paired replicas','',
        'STUDENT_VAL accuracy in percent, mean ± sample SD. Pass requires ≥99% individually '
        'on at least four seeds at one setting. Perfect counts use observed 100% only. '
        'Storage includes deployed state. Dense MACs exclude biases, scaling and nonlinearities. '
        'The metric file retains seed-level diagnostics, timing variation and throughput. Other Phase 4 qualifying costs appear in raw supplemental.json. CART storage uses pickle bytes. Fresh linear fits use float64.','',
        '| Model | MACs | Parameters | Bytes | Accuracy | ≥99% | Perfect | Reliable |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for m,group in data.items():
        r = group[0]
        lines.append(f"| {NAMES[m]} | {r['macs']} | {r['params']} | {r['bytes']} | "
                     f"{fmt(pct(group))} | {passes(group)}/5 | {pct(group).count(100)}/5 | "
                     f"{'Reference' if m=='Teacher' else 'Yes' if passes(group)>=4 else 'No'} |")
    lines += ['','## Paired accuracy differences','',
              'Frozen minus comparator in percentage points. Positive values favor frozen features. '
              'Numbers on the right count strictly higher accuracies.','',
              '| Frozen | Comparator | Difference ± SD | Wins |','|---|---|---:|---:|']
    for g in GROUPS:
        a = pct(data[g[0]])
        for m in g[1:]:
            b = pct(data[m])
            lines.append(f'| {NAMES[g[0]]} | {NAMES[m]} | {delta(a,b)} | '
                         f'{sum(x>y for x,y in zip(a,b))}/5 |')
    lines += ['','## Nonlinear successes on linear misses','',
              'Replica IDs below require every valid linear route to miss 99% and the frozen '
              'nonlinear readout to reach it. All seeds remain in the means above.','']
    for m in FOCUS:
        group = data[m]
        ids = [str(r['seed']) for r in group if r['linear_miss'] and r['accuracy']>=.99]
        lines.append(f"- {NAMES[m]} succeeded on {len(ids)} of "
                     f"{sum(bool(r['linear_miss']) for r in group)} linear misses "
                     f"({', '.join(ids) or 'none'}).")
    lines += ['','## Paired full latency differences','',
              'Microseconds per batch, mean ± sample SD of five differences between per-model '
              'medians. Negative values favor frozen features.','',
              '| Device | Batch | Frozen | vs RAW 28 | vs teacher | vs budget RAW | vs matched gate joint fit |',
              '|---|---:|---|---:|---:|---:|---:|']
    for device in DEVICES:
        for b in BATCHES:
            def sample(m):
                return [times[m,s,device,b,'full'] for s in SEEDS]
            for g in GROUPS:
                values = [delta(sample(g[0]),sample(m)) for m in REFS+[g[1],g[-1]]]
                lines.append(f"| {device} | {b} | {NAMES[g[0]]} | "+' | '.join(values)+' |')
    lines += ['','## Training and limits','',
        'Each staged comparison allows 60 TRAIN epochs at batch 2,048 with SELECT selection '
        '(30 million examples, 14,700 updates), then 200 FIT epochs at batch 1,024 with TUNE selection '
        '(20 million examples, 19,600 updates). RAW uses only FIT. These are ceilings per fit. '
        'AdamW has zero weight decay. The joint controls use true-label cross entropy, restart '
        'optimizer state at the boundary, and multiply 0.006 by 0.2 halfway through each stage. '
        'The frozen models inherit earlier development searches, feature scaling and checkpoint choices. '
        'Equal exposure does not ensure equal optimization quality.','',
        'Repeated validation exposure, selection of promising configurations and only five paired '
        'replicas limit inference. TEST and challenges stayed sealed. Neither a smaller readout nor '
        'a paired difference alone isolates dictionary learning. Compare the same architecture and '
        'gate before attributing a benefit to separate training. Timings include overhead on tiny '
        'networks and cannot predict performance at transformer scale. Recheck stability of the '
        '696-MAC comparison before drawing a broader conclusion.','']
    return lines


def render(bundle,rows,timings,device=None):
    if device is not None:
        gpu = {(r['model'],r['seed']):r for r in device}
        fields = ('max_score_delta','prediction_changes','gate_changes','max_feature_delta')
        rows = [dict(r,**{'gpu_'+f:gpu[r['model'],r['seed']][f] for f in fields})
                for r in rows]
    data,times = check(rows,timings)
    write_csv(bundle,rows,timings)
    lines = summary(data,times)
    if device is not None:
        lines += ['## Numerical replay','',
                  'Resident float32 inputs, one CPU thread or synchronized GPU, 20 warmups '
                  'and 100 measured calls per batch. Full calls include argmax. Component '
                  'timings are independent and need not add up. Model fields without a device '
                  'prefix use CPU replay. Throughput is inputs per second.','']
        for name,records in [('cpu',rows),('cuda',device)]:
            hardware, = {r['hardware'] for r in timings if r['device']==name}
            lines.append(f"- {hardware} had {sum(r['prediction_changes'] for r in records)} "
                         f"prediction changes and {sum(r['gate_changes'] for r in records)} "
                         f"changes to feature support across all model-input pairs. Maximum "
                         f"absolute score difference {max(r['max_score_delta'] for r in records):.6g}, "
                         f"maximum feature difference {max(r['max_feature_delta'] for r in records):.6g}.")
        lines.append('')
    out = bundle/'figures'
    out.mkdir(exist_ok=True)
    charts = [
        (costs,(data,'macs'),'Dense arithmetic and accuracy by model. Bars and dots share row order.'),
        (breakdown,(data,),'Dense costs include inactive rows. Training decoders are excluded.'),
        (paired,(data,True),'RAW widths use the largest integer width inside each MAC budget.'),
        (paired,(data,False),'Dense and gated controls train both layers jointly.'),
        (latency,(times,),'Mean ± sample SD across five per-replica median batch times.'),
        (costs,(data,'params'),'Deployed parameter count and accuracy by model.')]
    lines += ['## Figures','',
              'Accuracy panels show mean ± sample SD on a zoomed scale. SD can extend beyond '
              '100%. Dashed lines mark 99%. Open markers indicate fewer than four passes.','']
    for stem,(draw,args,caption) in zip(STEMS,charts,strict=True):
        with plt.style.context(STYLE):
            fig = draw(*args)
            fig.savefig(out/f'{stem}.png',dpi=300)
            fig.savefig(out/f'{stem}.pdf',metadata={'CreationDate':None,'ModDate':None})
            plt.close(fig)
        lines += [f'![{stem}](figures/{stem}.png)',f'[PDF](figures/{stem}.pdf) · {caption}','']
    (bundle/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
