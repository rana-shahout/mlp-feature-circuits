"""Phase 2.1. Ground-truth screens and fresh confirmations are disjoint."""
import csv
import json
import shutil
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict

from ..artifacts import digest
from ..minimal_cart.report import STYLE, plt, require

STEMS = ['accuracy-width','convergence','minimum-width','exact-controls','raw-discrepancy']
NAMES = {'raw': 'RAW', 'l1': 'Oracle L1'}
COLORS = {'raw': '#252525', 'l1': '#0076AC'}
# Historical T2 scores at ordered original seeds, Phase 2 metrics.csv SHA-256
# c3211cfe9db55a99cab9d6c2e1b7e21c5b78214611a8c7df8688df401f0a5bf0
REFERENCE = [
    ('Phase 2 A · 43', [.8291,.8451,.83865,.85795,.86385]),
    ('Phase 2 A · 64', [.88655,.85505,.84215,.85,.89115]),
    ('Phase 1 · 50 → 43', [.99825,.9874,.9951,.9991,.9994]),
]


def groups(rows):
    data = defaultdict(list)
    for r in rows:
        data[r['stage'],r['rep'],r['route'],int(r['width'])].append(r)
    seeds = {}
    for (stage, rep, route, width), group in data.items():
        group.sort(key=lambda r:int(r['seed']))
        ids = tuple(int(r['seed']) for r in group)
        require(len(set(ids)) == len(ids) == {'dev':2,'confirm':5,'positive':5,'diagnostic':3}[stage],
                (stage,rep,route,width))
        require(seeds.setdefault(stage,ids)==ids, 'Unpaired seeds')
        for r in group:
            require(0 <= float(r['accuracy']) <= 1, 'Invalid accuracy')
            if rep == 'l1':
                require(float(r['domain_accuracy'])*512 == round(float(r['domain_accuracy'])*512),
                        'Invalid exhaustive rate')
    return dict(data)


def rates(g):
    return [float(r['accuracy']) for r in g]


def count(g, exact):
    if exact:
        return sum(float(r['accuracy']) == 1 and
                   (r['rep']=='raw' or float(r['domain_accuracy']) == 1) for r in g)
    return sum(a >= .99 for a in rates(g))


def minimum(data, rep, route, exact):
    for (s,m,f,w), g in sorted(data.items()):
        if (s,m,f)==('confirm',rep,route) and (n:=count(g,exact)) >= 4:
            return f'{w} ({n}/5)'
    return 'Unmet'


def curves(data):
    fig, axes = plt.subplots(1,2,figsize=(15,7), sharey=True)
    for ax,(m,name) in zip(axes,NAMES.items()):
        for stage,route,label,marker,color in [
                ('dev','scratch','Screen (2)','x','#858B94'),
                ('confirm','scratch','Fresh scratch (5)','o',COLORS[m]),
                ('confirm','pruned','Fresh refit (5)','s','#BD5700')]:
            cells = [(w,rates(g)) for (s,r,f,w),g in sorted(data.items()) if (s,r,f)==(stage,m,route)]
            require(bool(cells),label)
            dodge = {'x': -.25, 'o': 0., 's': .25}[marker]
            ax.errorbar([w+dodge for w,_ in cells],[100*mean(a) for _,a in cells],
                        yerr=[100*stdev(a) for _,a in cells],label=label,marker=marker,
                        linestyle='none',color=color,elinewidth=1.4,markersize=5)
        ax.axhline(99,color='#714492',ls='--',lw=1.5,label='99%')
        ax.set(xlabel='Hidden width',title=name)
        ax.set_xticks([8,16,24,32,40,48,56,64] if m=='raw' else [1,3,5,7,9,11,13,16])
        ax.legend(loc='upper center', bbox_to_anchor=(.5,-.27),ncol=2,fontsize=15)
    axes[0].set_ylabel('Validation accuracy (%)')
    fig.suptitle('Recursive Majority T2 · Mean ± sample SD')
    fig.subplots_adjust(top=.79,bottom=.31)
    return fig


def convergence(data):
    fig,axes = plt.subplots(1,2,figsize=(15,7),sharey=True)
    for ax,(rep,w) in zip(axes,[('raw',43),('l1',6)]):
        for j,r in enumerate(data['confirm',rep,'scratch',w]):
            path = Path(r['history'])
            require(digest(path)==r['history_sha256'], 'History hash')
            hist = json.loads(path.read_text())['history']
            require(len(hist)==int(r['epochs']), 'History length')
            vals = [100*float(h['score']) for h in hist]
            best = int(r['best_epoch'])
            ax.plot(range(1,len(hist)+1),vals,color=COLORS[rep],lw=1.6,alpha=.68)
            ax.scatter([best],[vals[best-1]],s=70,marker='o',color=COLORS[rep])
        ax.axhline(99,color='#714492',ls='--',lw=1.5)
        ax.set(title=f'{NAMES[rep]} · width {w}',xlabel='Epoch')
    axes[0].set_ylabel('TUNE accuracy (%)')
    fig.suptitle('Recursive Majority T2 · Scratch convergence')
    fig.text(.5,.02,'Five fresh runs per panel. Dots mark selected epochs. Dashed line marks 99%.',
             ha='center',fontsize=16)
    fig.subplots_adjust(top=.79,bottom=.23)
    return fig


def table(title, headers, cells, note):
    fig,ax = plt.subplots(figsize=(15,5.8))
    ax.axis('off')
    t = ax.table(cellText=cells,colLabels=headers,bbox=[0,.10,1,.85],cellLoc='center')
    t.auto_set_font_size(False)
    t.set_fontsize(17)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor('#afbdca')
        cell.set_facecolor('#dbe6f3' if not r else ('#edf1f6' if not c else 'white'))
    fig.suptitle('Recursive Majority T2 · '+title)
    fig.text(.5,.04,note,ha='center',fontsize=16)
    fig.subplots_adjust(left=.025,right=.975,top=.88)
    return fig


def report(raw, bundle):
    out = bundle/'figures'
    out.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(raw/'metrics.csv',bundle/'metrics.csv')
    with (raw/'metrics.csv').open(newline='') as f:
        data = groups(csv.DictReader(f))
    proof = json.loads((raw/'controls.json').read_text())
    minima = [[name,route,minimum(data,rep,route,False),minimum(data,rep,route,True)]
              for rep,name in NAMES.items() for route in ['scratch','pruned']]
    head = ['Input','Route','≥99%','100%']
    control = []
    for w,source in [(4,'Constructed'),(5,'Reduced'),(6,'Phase 2 fit')]:
        item = proof['models'][str(w)]
        require(item['correct']==512 and item['min_margin']>0,'Invalid certificate')
        a = data['confirm','l1','scratch',w]
        b = data['diagnostic','l1','scratch',w]
        control.append([w,source,f"{item['correct']}/512",f"{item['min_margin']:.5g}",
                        f'{count(a,True)}/5',f'{count(b,True)}/3'])
    chead = ['Width','Control','Correct','Min margin','Fresh exact','Extra exact']
    refs = REFERENCE + [('Replay · 43',rates(data['positive','raw','scratch',43])),
                        ('Replay · 50 → 43',rates(data['positive','raw','pruned',43]))]
    discrepancy = [[label,f'{100*mean(a):.3f}',f'{100*stdev(a):.3f}',f'{sum(x>=.99 for x in a)}/5']
                   for label,a in refs]
    dhead = ['RAW training','Accuracy (%)','SD (pp)','≥99%']
    panels = [
        (curves, (data,), 'Means ± sample SD on STUDENT_VAL. Screen and refit markers shift left and right by ¼ unit for visibility. Intervals may extend above 100%.'),
        (convergence,(data,), 'Each line ends when training stops. These are optimization traces on TUNE.'),
        (table,('Smallest qualifying width',head,minima,
                'At least four of five fresh runs. L1 exact also requires all 512 inputs.'),
         'Pruned widths include extra training from a larger checkpoint.'),
        (table,('Oracle L1 · Exhaustive checks',chead,control,
                'Margins use different score scales. Fresh and extra columns exclude the controls.'),
         'Margin is the minimum signed score. Only the learned controls share a logit scale.'),
        (table,('RAW · Original five seeds',dhead,discrepancy,
                'STUDENT_VAL means and sample SD. Arrows denote seven sequential deletion and refit steps.'),
         'The historical controls reuse Phase 2 validation records. Replay uses the original paired seeds.')]
    lines = ['# Training and width validation on Recursive Majority T2','',
             'Does the Phase 1 recipe resolve the RAW training gap? The matched comparison uses true labels, '
             'identical TRAIN rows and the same optimization budget across RAW and Oracle L1. '
             'TEST and challenges stayed sealed.','']
    for title,headers,cells in [('Reliable widths',head,minima),('RAW discrepancy',dhead,discrepancy),
                                ('Exact Oracle L1 controls',chead,control)]:
        lines += [f'## {title}','','| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]
        lines += ['| '+' | '.join(map(str,row))+' |' for row in cells]+['']
    lines += ['## Interpretation','',
              'The historical Phase 1 model inherited a width-50 fit and seven refits. Phase 2 used '
              'two independent scratch starts of 800 Adam steps with batches of 512 drawn with replacement '
              'from 100,000 FIT examples. Learning rate fell from 0.03 to 0.003 after 600 steps. '
              'It selected by STUDENT_VAL accuracy then cross entropy every 100 steps without early stopping. '
              'Both datasets sample uniform 27-bit inputs. Both recipes use default linear initialization, '
              'one hidden ReLU layer, two scores and cross entropy.','',
              'The replay uses 500,000 TRAIN examples shuffled each epoch, batch 2,048 and AdamW with '
              'zero decay. Up to 100 epochs means 24,500 steps. The learning rate drops from 0.003 to '
              '0.0006 after epoch 50. TUNE accuracy then cross entropy select checkpoints with 20 epochs '
              'of patience. Each deletion starts from the prior weights with a fresh optimizer at 0.00075 '
              'for up to 25 epochs. Multiple factors changed together, so no single cause is identified.','',
              'Only fresh confirmations qualify at four of five per common width and route. Counts in '
              'parentheses show joint passes. RAW 100% applies only to validation. Oracle L1 exact also '
              'requires 512/512. Unmet means no reliable success among tested widths. Width four is a '
              'constructive upper bound. Width five derives from a trained width-six checkpoint by removing '
              'a never-active unit. Neither is evidence of reliable scratch optimization at that width. '
              'Screening and repeated validation limit generalization claims. Compare scratch and refit '
              'separately before interpreting the width gap.','']
    for stem,(draw,args,caption) in zip(STEMS,panels,strict=True):
        with plt.style.context(STYLE):
            fig = draw(*args)
            for ext in ['png','pdf']:
                fig.savefig(out/f'{stem}.{ext}',dpi=300)
            plt.close(fig)
        lines += [f'![{stem}](figures/{stem}.png)',f'[PDF](figures/{stem}.pdf) · {caption}','']
    (bundle/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
