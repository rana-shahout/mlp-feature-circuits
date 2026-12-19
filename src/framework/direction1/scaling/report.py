"""Locked Phase 6.1A validation figures. All seed series retain pairing."""
import csv
import json
from collections import defaultdict
import numpy as np
from ..minimal_cart.report import plt, STYLE, COLORS

STEMS = ['overview']+[f'layer-{i:02d}' for i in range(30)]
SIZES = [8192,100000,500000,1000000]
LABELS = ['8,192','100k','500k','1M']
MAIN = [('RAW','affine'),('RAW','mlp'),('TC','affine'),('TC','mlp'),('DIRECT','direct')]
NAMES = ['Direct affine','Direct MLP','TC affine','TC MLP','Joint fit']
INK = [COLORS['raw'],COLORS['sae'],COLORS['tc'],COLORS['joint'],'#168545']
FULL = '#777777'


def pct(group):
    return np.array([r['accuracy'] for r in group])*100


def validate(rows):
    groups=defaultdict(dict)
    seeds=set()
    for r in rows:
        key=tuple(r[k] for k in ('layer','condition','n','eval_condition','fixed','method','family'))
        if r['seed'] in groups[key] or not 0<=r['accuracy']<=1:
            raise ValueError(key)
        groups[key][r['seed']]=r
        seeds.add(r['seed'])
    if len(seeds)!=5 or any(set(v)!=seeds for v in groups.values()):
        raise ValueError('Unpaired seeds')
    return {k:[v[s] for s in sorted(seeds)] for k,v in sorted(groups.items())}


def get(g,l,i=0,n=100000,c='random',e=None,fixed=False):
    return g[l,c,n,e or c,fixed,*(MAIN[i] if isinstance(i,int) else i)]


def summarize(g,l):
    a,b=[get(g,l,i,1000000) for i in (0,1)]
    gap=pct(a)-pct(b)
    lo,hi=a[0]['gap_low'],a[0]['gap_high']
    verdict='Inconclusive'
    if all(r['converged'] for r in a+b):
        if (gap>0).sum()>=4 and lo>0:
            verdict='Persists'
        elif gap.mean()<=0 and hi<=.25:
            verdict='Closes'
    return dict(verdict=verdict,delta=gap.mean(),sd=gap.std(ddof=1),lo=lo,hi=hi)


def records(g,summary):
    for key,v in g.items():
        l,c,n,e,fixed,m,f=key
        a=pct(v)
        if len(set(r['full'] for r in v))!=1:
            raise ValueError('Full-model drift')
        fields=dict(mean_pct=a.mean(),sd_pp=a.std(ddof=1),layer_verdict=summary[l]['verdict'])
        routes=[g[key[:6]+(head,)] for head in ('affine','native') if key[:6]+(head,) in g]
        for j in (1,2,5):
            target=v[0]['full']*100-j
            fields[f'passes_{j}']=int((a>=target).sum())
            if routes:
                lin=np.array([pct(group)>=target for group in routes])
                fields[f'linear_{j}']=('solvable' if max(lin.sum(1))>=4 else
                    'unmet' if all(r['converged'] for group in routes for r in group)
                    else 'inconclusive')
                if f=='mlp':
                    fields[f'nonlinear_only_{j}']=[r['seed'] for r,ok in
                                                  zip(v,(a>=target)&~lin.any(0)) if ok]
        for r in v:
            yield dict(r,**fields)


def export(fig,out,name):
    handles={}
    for ax in fig.axes:
        for h,k in zip(*ax.get_legend_handles_labels()):
            handles[k]=h
    fig.legend(handles.values(),handles.keys(),loc='outside lower center',ncols=3,fontsize=16)
    fig.savefig(out/(name+'.png'),dpi=300)
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def series(ax,x,v,i):
    a=np.array([pct(group) for group in v])
    ax.errorbar(x,a.mean(1),yerr=a.std(1,ddof=1),lw=2,elinewidth=1,ms=5,
                color=INK[i],marker='os^DX'[i],label=NAMES[i],capsize=2)
    ax.set_ylabel('Top-1 accuracy (%)',fontsize=17)


def reference(ax,x,groups):
    ax.plot(x,[v[0]['full']*100 for v in groups],color=FULL,ls='--',label='Full transformer')


def overview(out,g,stats):
    fig,axes=plt.subplots(2,1,figsize=(15,10),layout='constrained')
    x=np.arange(30)
    for i in range(5):
        series(axes[0],x,[get(g,l,i,1000000) for l in x],i)
    reference(axes[0],x,[get(g,l,n=1000000) for l in x])
    axes[0].set_title('Random windows · 1M training targets per stage · mean ± seed SD')
    ax=axes[1]
    ax.axhline(0,color=FULL,ls=':')
    for l in x:
        row=stats[l]
        color={'Persists':'#1976ba','Closes':'#c95a00','Inconclusive':FULL}[row['verdict']]
        ax.vlines(l,row['lo'],row['hi'],color=color)
        ax.scatter(l,row['delta'],color=color,label=row['verdict'])
    ax.set_title('Direct affine minus direct MLP · 95% document intervals')
    ax.set_ylabel('Difference (pp)')
    ax.set_xlabel('MLP input layer (zero-based)')
    for a in axes:
        a.set_xticks([0,5,10,15,20,25,29])
    export(fig,out,'overview')


def profile(out,g,l,stats):
    fig,axes=plt.subplots(4,2,figsize=(16,19),layout='constrained')
    fig.suptitle(f"Layer {l} · direct affine advantage at 1M: {stats['verdict'].lower()}\n"
                 "Validation accuracy · mean ± sample SD across five seeds",fontsize=22)
    for ax,title,conditions,ticks,methods in [
            (axes[0,0],'Random windows · targets per stage',[(n,'random',None,False) for n in SIZES],LABELS,5),
            (axes[0,1],'Equal updates · targets per stage',[(n,'random',None,True) for n in SIZES],LABELS,2),
            (axes[1,0],'Matched history (tokens) · 100k',[(100000,'c'+str(n),None,False) for n in (32,128,512)],
             ['32','128','512'],5)]:
        for i in range(methods):
            v=[get(g,l,i,*args) for args in conditions]
            series(ax,range(len(ticks)),v,i)
        reference(ax,range(len(ticks)),v)
        ax.set_xticks(range(len(ticks)),ticks)
        ax.set_title(title,fontsize=19)
    ax=axes[1,1]
    for j,e in enumerate(('opening','random')):
        x=np.arange(2)+j*2.6
        for i in range(5):
            v=[get(g,l,i,c=c,e=e) for c in ('opening','random')]
            series(ax,x,v,i)
        reference(ax,x,v)
    ax.set_xticks([0,1,2.6,3.6],['O → O','R → O','O → R','R → R'])
    ax.set_title('Train → evaluate · opening O or random R · 100k',fontsize=17)
    ax=axes[2,0]
    for j,(m,label) in enumerate(zip(['RAW','FIT','SAE','TC','JOINT','RANDOM'],
                                     ['Direct','FIT','SAE','TC','JOINT','Rnd'])):
        for f,dx,color,shape in [('affine',-.16,INK[0],'o'),('mlp',0,INK[1],'s'),('native',.16,INK[2],'^')]:
            if f=='native' and m not in ('TC','JOINT'):
                continue
            y=pct(get(g,l,(m,f)))
            ax.errorbar(j+dx,y.mean(),y.std(ddof=1),fmt=shape,color=color,ms=6)
    ax.axhline(get(g,l)[0]['full']*100,color=FULL,ls='--')
    ax.set_xticks(range(6),['Direct','FIT','SAE','TC','JOINT','Rnd'],fontsize=15)
    ax.set_ylabel('Top-1 accuracy (%)',fontsize=17)
    ax.set_title('100k random · ● affine   ■ MLP   ▲ native',fontsize=18)
    ax=axes[2,1]
    a=[get(g,l,i,1000000) for i in range(5)]
    for i,v in enumerate(a):
        for j,k in enumerate(('converged','overfit')):
            ax.barh(i+(j-.5)*.36,sum(bool(r[k]) for r in v),.34,color=INK[i],alpha=1 if not j else .5,
                    hatch='//' if j else None)
    ax.set_yticks(range(5),NAMES,fontsize=15)
    ax.set_xticks(range(6))
    ax.set_xlim(0,5.1)
    ax.set_title('1M final stage · converged / hatched overfit',fontsize=17)
    ax.set_xlabel('Seed count',fontsize=17)
    for i,ax in enumerate(axes[3]):
        for row in a[i]:
            h=row['history']
            for name,style in [('train','-'),('tune','--')]:
                ax.plot([v['step'] for v in h],[v[name] for v in h],color=INK[i],ls=style,alpha=.6,lw=1.8)
        ax.set_title(f'{NAMES[i]} · 1M · train solid, tune dashed',fontsize=17)
        ax.set_xlabel('FIT optimizer updates',fontsize=17)
        ax.set_ylabel('CE (nats/token)',fontsize=17)
    export(fig,out,STEMS[l+1])


def render(bundle,rows):
    g=validate(rows)
    stats=[summarize(g,l) for l in range(30)]
    values=list(records(g,stats))
    fields=sorted(set().union(*(r.keys() for r in values)))
    with (bundle/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for row in values:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v
                             for k,v in row.items()})
    out=bundle/'figures'
    out.mkdir(exist_ok=True)
    lines=['# SmolLM2-135M · Data and optimization','',
        'Does a direct affine probe retain its advantage over a width-32 MLP? Each layer uses its own '
        'fits on TinyStories and a fresh document-disjoint validation sample. The target is the observed '
        'next token across 49,152 classes. TEST stayed sealed.','',
        'The primary comparison uses 1M random-window training targets per stage. '
        'Direct probes use TRAIN and FIT. FIT-only probes give the historical exposure control. '
        'Activity, dead features and reconstruction refer to the original training condition’s validation windows. '
        'Fixed-update endpoints have no postselection overfitting flag. First-stage convergence is recorded separately. '
        'Joint fit trains both hidden layers together. TC predicts labels, SAE reconstructs activations, '
        'JOINT combines objectives and Rnd uses frozen random features.','',
        'An advantage persists with converged final stages on all ten fits, at least four positive seed differences '
        'and a positive lower bound on the paired 95% document interval. It closes with convergence, '
        'nonpositive mean and an upper bound at most 0.25 pp. Other cases remain inconclusive. '
        'Each interval conditions on fitted models. Layer comparisons share validation documents.','',
        'Qualification requires at least four seeds at or above the full transformer minus one point '
        'on the same windows. metrics.csv includes two- and five-point criteria, native and fresh linear '
        'checks, convergence, histories and paired diagnostics. Unresolved linear failures cannot establish '
        'nonlinear simplification.','',
        '| Layer | Full (%) | Affine (%) | MLP (%) | Paired gap ± SD (pp) | Document interval | Advantage |',
        '|---:|---:|---:|---:|---:|---:|---|']
    for l,s in enumerate(stats):
        a,b=[get(g,l,i,1000000) for i in (0,1)]
        lines.append(f"| {l} | {100*a[0]['full']:.3f} | {pct(a).mean():.3f} | {pct(b).mean():.3f} | "
                     f"{s['delta']:+.3f} ± {s['sd']:.3f} | [{s['lo']:.3f}, {s['hi']:.3f}] | {s['verdict']} |")
    lines+=['','## Interpretation and limits','',
            'Equal-update fits compare diversity at a common endpoint. Context windows match the same targets '
            'in long documents, a distinct population from the random-window scaling study. '
            'Opening effects may reflect repetitive wording. Check overfitting and unresolved fits before '
            'choosing a common recipe. Do not extrapolate beyond this corpus and frozen model.','',
            '## Figures','',
            'Bars show sample SD over five seeds. Each loss trace follows one seed to its stopping point. '
            'Training loss covers the preceding update interval. Tuning loss is measured at the checkpoint. '
            'Each accuracy panel uses the corresponding full transformer as the dashed reference.','']
    with plt.style.context(STYLE):
        overview(out,g,stats)
        for l in range(30):
            profile(out,g,l,stats[l])
    for name in STEMS:
        lines += [f'![{name}](figures/{name}.png)',f'[Vector PDF · {name}](figures/{name}.pdf)','']
    (bundle/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
