"""Phase 6.1B. Plot only recorded comparisons from locked screening and validation."""
import csv
import json
from collections import defaultdict

import numpy as np

from ..minimal_cart.report import COLORS, STYLE, plt

STEMS = ['overview'] + [f'layer-{i:02d}' for i in range(30)]
WIDTHS = (8, 32, 64, 128, 256)
DICTS = (32, 64, 128, 256, 512, 1024)
METHODS = ('SAE','TC','JOINT','RANDOM')
INK = {m:COLORS[m.lower()] for m in (*METHODS,'RAW')}
INK.update(JNL='#b6225c', TWIN='#168545', factor='#937000')
RAW = ('RAW',0,False)
JOINT = ('JOINT',256,False)
JNL = ('JNL',256,False)


def pct(v):
    return np.array([x['accuracy'] for x in v])*100


def qualify(v,j):
    return np.rint(pct(v)*1000) >= np.rint(v[0]['full']*100000)-j*1000


def group(rows):
    keys = defaultdict(dict)
    seeds = defaultdict(set)
    full = defaultdict(set)
    for r in rows:
        key = tuple(r[k] for k in ('layer','stage','method','d','sparse','family','k','pretrained'))
        if r['seed'] in keys[key] or not 0 <= r['accuracy'] <= 1:
            raise ValueError(key)
        keys[key][r['seed']] = r
        seeds[r['stage']].add(r['seed'])
        full[r['stage']].add(r['full'])
    if len(seeds['screen']) != 1 or len(seeds['confirm']) != 5 or any(len(v)!=1 for v in full.values()):
        raise ValueError('Split or seed drift')
    g = {}
    for k,v in sorted(keys.items()):
        if set(v) != seeds[k[1]]:
            raise ValueError(k)
        g[k] = [v[s] for s in sorted(v)]
    return g


def records(g):
    for k,v in g.items():
        a = pct(v)
        fields = dict(mean_pct=a.mean(),sd_pp=a.std(ddof=1) if len(v)>1 else None)
        if k[1]=='confirm':
            routes = [g[key] for key in (k[:5]+(f,0,False) for f in ('affine','native'))
                      if key in g and not (k[2]=='JNL' and key[5]=='native')]
            if k[2]=="RAW":
                routes.extend(g[k[:5]+("factor",w,False)] for w in (*WIDTHS,576)
                              if k[:5]+("factor",w,False) in g)
            for j in (1,2,5):
                ok = qualify(v,j)
                fields[f'passes_{j}'] = int(ok.sum())
                if routes:
                    lin = np.array([qualify(x,j) for x in routes])
                    fields[f'linear_{j}'] = ('solvable' if max(lin.sum(1))>=4 else
                        'unmet' if all(x['converged'] for route in routes for x in route)
                        else 'inconclusive')
                    if k[5]=='mlp':
                        fields[f'nonlinear_only_{j}'] = [x['seed'] for x,y in zip(v,ok & ~lin.any(0)) if y]
        for r in v:
            yield dict(r,**fields)


def get(g,l,rep=RAW,k=32,f='mlp',pre=False,stage='confirm'):
    return g[l,stage,*rep,f,k,pre]


def minimum(g,l,rep,j=1):
    return next((k for k in WIDTHS if qualify(get(g,l,rep,k),j).sum()>=4),'Unmet')


def winner(g,l):
    rep, = {k[2:5] for k,v in g.items() if k[:2]==(l,'confirm') and v[0]['selected']
            and k[2] in METHODS[:3]}
    return rep


def name(rep):
    m,d,s = rep
    return f"{m} {d} {'sparse' if s else 'dense'}"


def draw(ax,groups,method,label,marker='o',offset=0,line=True):
    y=np.stack([pct(v) for v in groups])
    x=np.arange(len(y))+offset
    ax.errorbar(x,y.mean(1),y.std(axis=1,ddof=1) if y.shape[1]>1 else None,
                fmt=marker+('-' if line else ''),label=label,color=INK[method],ms=7,capsize=4)


def save(fig,out,stem):
    labels={}
    for ax in fig.axes:
        handles,names=ax.get_legend_handles_labels()
        labels.update(zip(names,handles))
    fig.legend(labels.values(),labels.keys(),loc='outside lower center',ncols=4,fontsize=16)
    fig.savefig(out/(stem+'.png'),dpi=300)
    fig.savefig(out/(stem+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def profile(g,l,out):
    rep=winner(g,l)
    fig,axes=plt.subplots(5,2,figsize=(16,24),layout='constrained')
    fig.suptitle(f'Layer {l} · {name(rep)} selected on SCREEN\n'
                 f'Smallest reliable MLP within 1 pp of full model   ·   RAW {minimum(g,l,RAW)}   ·   '
                 f'Selected {minimum(g,l,rep)}',fontsize=22)
    def panel(i,title,ticks):
        ax=axes.flat[i]
        stage='screen' if i in (0,1,8,9) else 'confirm'
        ax.set_title(('Screen' if i in (0,1,8,9) else 'Validation')+' · '+title,fontsize=18)
        ax.set_xticks(range(len(ticks)),ticks,fontsize=16)
        ax.set_ylabel('Top-1 accuracy (%)',fontsize=17)
        a=get(g,l,RAW,stage=stage)
        ax.axhline(100*a[0]['full'],ls='--',color='#666666',label='Full model')
        return ax
    a=panel(0,'Dense encoder width, MLP 32',DICTS)
    b=panel(1,'Gating, MLP 32',['256\ndense','256\nsparse','1024\ndense','1024\nsparse'])
    for m,marker in zip(METHODS,'os^D'):
        draw(a,[get(g,l,(m,d,False),stage='screen') for d in DICTS],m,m,marker)
        draw(b,[get(g,l,(m,d,s),stage='screen') for d in (256,1024) for s in (False,True)],
             m,m,marker,(METHODS.index(m)-1.5)*.09,False)
    ks=(*WIDTHS,576)
    a=panel(2,'Direct bottleneck width',ks)
    for f,m,label,marker in [('factor','factor','Factorized','D'),('mlp','RAW','RAW MLP','o')]:
        draw(a,[get(g,l,RAW,k,f) for k in ks],m,label,marker)
    y=pct(get(g,l,RAW,0,'affine'))
    a.axhline(y.mean(),color=INK['RAW'],ls=':',label='RAW affine')
    a.axhspan(y.mean()-y.std(ddof=1),y.mean()+y.std(ddof=1),color=INK['RAW'],alpha=.1)
    a=panel(3,'Readout width',WIDTHS)
    for r,label,marker in [(RAW,'RAW MLP','o'),(rep,'Selected','s')]:
        draw(a,[get(g,l,r,k) for k in WIDTHS],r[0],label,marker)
    a=panel(4,'JOINT decoder transfer',['Native','Affine','MLP 8','MLP 32'])
    for r,marker,off in [(JOINT,'^',-.06),(JNL,'s',.06)]:
        draw(a,[get(g,l,r,32 if r==JNL else 0,'native'),get(g,l,r,0,'affine'),
                get(g,l,r,8),get(g,l,r)],r[0],r[0],marker,off,False)
    a=panel(5,'Projection, MLP 32',['Learned','Pretrained'])
    for r,label,marker,off in [(RAW,'RAW MLP','o',-.06),(rep,'Selected','s',.06)]:
        draw(a,[get(g,l,r,pre=p) for p in (False,True)],r[0],label,marker,off,False)
    a=panel(6,'Selected encoder',['Native','Fresh affine','MLP 8','MLP 32'])
    if rep[0]=='SAE':
        a.text(.08,.15,'N/A',transform=a.transAxes,fontsize=16)
    v=([get(g,l,rep,0,'native')] if rep[0]!='SAE' else [])+[get(g,l,rep,0,'affine'),get(g,l,rep,8),get(g,l,rep)]
    draw(a,v,rep[0],'Selected','s',4-len(v),False)
    a=panel(7,'Matched controls, MLP 32',['RAW','Random','Selected','Joint fit'])
    for i,(r,label,marker) in enumerate([(RAW,'RAW MLP','o'),(('RANDOM',*rep[1:]),'RANDOM','D'),
                                         (rep,'Selected','s'),(('TWIN',*rep[1:]),'Joint fit','^')]):
        draw(a,[get(g,l,r)],r[0],label,marker,i,False)
    a=panel(8,'Family leaders by readout width',WIDTHS)
    b=panel(9,'Interaction, dense',['32 × 32','32 × 128','1024 × 32','1024 × 128'])
    for i,(m,marker) in enumerate(zip(METHODS[:3],'os^')):
        lead,={key[2:5] for key,v in g.items() if key[:3]==(l,'screen',m) and v[0]['leader']}
        draw(a,[get(g,l,lead,k,stage='screen') for k in WIDTHS],m,m,marker)
        draw(b,[get(g,l,(m,d,False),k,stage='screen') for d in (32,1024) for k in (32,128)],
             m,m,marker,(i-1)*.10,False)
    save(fig,out,STEMS[l+1])


def overview(g,out):
    fig,axes=plt.subplots(2,1,figsize=(16,11),layout='constrained')
    fig.suptitle('Fresh validation · mean ± sample SD across five paired fits',fontsize=23)
    for rep,k,f,m,label,marker in [(RAW,0,'affine','RAW','RAW affine','o'),
            (RAW,32,'mlp','factor','RAW MLP 32','D'),(None,32,'mlp','TC','Selected MLP 32','s'),
            (None,32,'twin','TWIN','Joint fit 32','^')]:
        groups=[]
        for l in range(30):
            r=rep or winner(g,l)
            groups.append(get(g,l,('TWIN',*r[1:]),k) if f=='twin' else get(g,l,r,k,f))
        draw(axes[0],groups,m,label,marker)
    axes[0].axhline(100*get(g,0)[0]['full'],ls='--',color='#777777',label='Full model')
    axes[0].set_ylabel('Top-1 accuracy (%)')
    axes[1].set_title('Smallest tested MLP within 1 pp of the full model on ≥4 seeds')
    for offset,m,marker in [(-.1,'factor','D'),(.1,'TC','s')]:
        vals=[minimum(g,l,RAW if offset<0 else winner(g,l)) for l in range(30)]
        axes[1].plot(np.arange(30)+offset,[(*WIDTHS,'Unmet').index(x) for x in vals],
                     marker,color=INK[m],ms=8)
    axes[1].set_yticks(range(6),(*WIDTHS,'Unmet'))
    axes[1].set_ylabel('Hidden width')
    axes[1].set_xlabel('Transformer layer')
    for ax in axes:
        ax.set_xticks(np.arange(0,30,2))
    save(fig,out,STEMS[0])


def render(bundle,rows):
    g=group(rows)
    values=list(records(g))
    with (bundle/'metrics.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=sorted(set().union(*(v.keys() for v in values))))
        w.writeheader()
        for v in values:
            w.writerow({k:json.dumps(x,sort_keys=True) if isinstance(x,(dict,list)) else x for k,x in v.items()})
    out=bundle/'figures'
    out.mkdir(exist_ok=True)
    lines=['# Feature and readout scaling on TinyStories','',
        'Can frozen features support a narrower next-token predictor? Each layer uses only the '
        'normalized SmolLM2-135M MLP input. Accuracy scores the actual next token across 49,152 classes. '
        'TEST remained sealed.','',
        'Screen panels use one development seed at 100k targets per stage. Family leaders and the selected '
        'encoder use SCREEN accuracy with a learned vocabulary head and width-32 MLP. Interaction labels give '
        'encoder width × MLP width. Validation panels use 500k targets per stage and fresh documents. '
        'Bars and shading show ± one sample SD over five paired seeds. The full reference uses identical positions.','',
        'SAE reconstructs inputs, TC predicts tokens, JOINT does both and JNL replaces the JOINT token head '
        'with an MLP. Native heads participate in encoder fitting. Fresh heads see independent FIT labels. '
        'Joint fit trains both hidden layers together. Pretrained denotes learned alignment and the frozen output route.','',
        'Reliable widths require four of five seeds at a common setting within one percentage point '
        'of the full transformer. Unmet is categorical. The matched width set excludes the RAW-only 576 diagnostic. '
        'Check affine successes, unresolved optimization and paired intervals in metrics.csv before interpreting '
        'small widths. Isolated layer differences are exploratory and native performance may reflect co-adaptation.','',
        '| Layer | Selected | Full (%) | RAW affine (%) | Selected MLP 32 (%) | RAW width | Selected width |',
        '|---:|---|---:|---:|---:|---:|---:|']
    with plt.style.context(STYLE):
        overview(g,out)
        for l in range(30):
            r=winner(g,l)
            a=pct(get(g,l,RAW,0,'affine'))
            b=pct(get(g,l,r))
            lines.append(f"| {l} | {name(r)} | {get(g,l)[0]['full']*100:.3f} | "
                         f"{a.mean():.3f} ± {a.std(ddof=1):.3f} | {b.mean():.3f} ± {b.std(ddof=1):.3f} | "
                         f"{minimum(g,l,RAW)} | {minimum(g,l,r)} |")
            profile(g,l,out)
    lines+=['','Review paired transfer differences and matched direct controls before choosing a representation.','']
    for stem in STEMS:
        lines.extend([f'![{stem}](figures/{stem}.png)',f'[Vector PDF · {stem}](figures/{stem}.pdf)',''])
    (bundle/'SUMMARY.md').write_text('\n'.join(lines))
