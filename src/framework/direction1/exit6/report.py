"""Confirmatory validation report. No model selection is performed here."""
import csv
import json
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from ..minimal_cart.report import plt, STYLE, COLORS

STEMS = ['layer-accuracy','feature-mlp','tree-size','mlp-width','matched-architecture',
         'total-cost','linear-nonlinear','coverage','latency','breakdown']
METHODS = ('RAW','SAE','TC','JOINT','RANDOM')
NAMES = dict(RAW='Direct', SAE='SAE', TC='TC', JOINT='JOINT', RANDOM='Random',
             DIRECT='Joint fit', FULL='Transformer')
PALETTE = {m: COLORS[m.lower()] for m in METHODS} | {'DIRECT':'#168545','FULL':'#5c677c'}
LAYERS = range(30)
SITES = (0,15,29)
MARGINS = (1,2,5)


def group(rows):
    groups = defaultdict(dict)
    seeds = set()
    for r in rows:
        key = tuple(r[name] for name in ('layer','method','d','k','family','width','cap','limit'))
        s = r['seed']
        if s in groups[key] or key[0] not in LAYERS or not 0<=r['accuracy']<=1:
            raise ValueError(f'Duplicate or invalid result {key}, {s}')
        groups[key][s] = r
        seeds.add(s)
    if len(seeds)!=5 or any(set(v)!=seeds for v in groups.values()):
        raise ValueError('Unpaired confirmation grid')
    return {k:[v[s] for s in sorted(seeds)] for k,v in sorted(groups.items())}


def fixed(layer,method,family='mlp',width=32,cap='none',limit=0):
    return (layer,method,0 if method=='RAW' else 32,0,family,width,cap,limit)


def scores(v):
    return np.array([r['accuracy'] for r in v])*100


def draw(ax,x,v,m,label=None):
    a = np.array(v)
    ax.errorbar(x,a.mean(1),yerr=a.std(1,ddof=1),label=label or NAMES[m],
                color=PALETTE[m],marker='os^DvX'[list(NAMES).index(m)],ms=5,
                lw=2,elinewidth=1,capsize=2,ls='--' if m in ('DIRECT','RANDOM') else '-')


def deck(n=1):
    return plt.subplots(1,n,figsize=(max(11,n*6.4),5.5),squeeze=False,
                        layout='constrained')


def export(fig,out,i):
    handles = {}
    for ax in fig.axes:
        for h,k in zip(*ax.get_legend_handles_labels()):
            handles[k]=h
    if handles:
        fig.legend(handles.values(),handles.keys(),loc='outside lower center',
                   ncols=min(4,len(handles)),fontsize=15)
    fig.savefig(out/(STEMS[i]+'.png'),dpi=300)
    fig.savefig(out/(STEMS[i]+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def charts(groups,timings,out,full,uni):
    def ref(ax):
        ax.axhline(full,color=PALETTE['FULL'],ls=':',label='Transformer')
        ax.axhline(uni,color='#969696',ls='-.',label='Unigram')
        ax.set_ylabel('Top-1 accuracy (%)')
        ax.set_ylim(bottom=0)
    def axis(ax):
        ax.set_xlabel('MLP input layer (zero-based)')
        ax.set_xticks([0,5,10,15,20,25,29])
    def by_layer(m,f):
        return [scores(groups[fixed(l,m,*f)]) for l in LAYERS]
    mlp = ('mlp',32)
    affine = ('affine',0)
    cart = ('cart',0,'leaves',64)
    fig,axes=deck(3)
    for ax,f,title in zip(axes[0],(affine,cart,mlp),('Fresh affine','CART · 64 leaves','MLP · width 32')):
        for m in METHODS:
            draw(ax,LAYERS,by_layer(m,f),m)
        ax.set_title(title)
        axis(ax)
        ref(ax)
    export(fig,out,0)
    for idx,base,sub,methods,ylabel in [
        (1,by_layer('RAW',mlp),mlp,METHODS[1:],'MLP minus direct MLP (pp)'),
        (4,by_layer('DIRECT',('direct',32)),mlp,METHODS[1:],'Frozen minus joint fit (pp)'),
        (6,None,mlp,METHODS,'MLP minus fresh affine (pp)')]:
        fig,axes=deck()
        ax=axes[0,0]
        for m in methods:
            diff=np.array(by_layer(m,sub))-np.array(base if base is not None else by_layer(m,affine))
            draw(ax,LAYERS,diff,m)
        ax.axhline(0,color='gray',ls=':')
        axis(ax)
        ax.set_ylabel(ylabel)
        export(fig,out,idx)

    fig,axes=deck(2)
    for ax,cap,col,title in zip(axes[0],('leaves','depth'),('nodes','depth'),
                               ('Mean realized nodes','Mean realized depth')):
        for m in METHODS:
            variants=sorted(k for k in groups if k[:7]==fixed(15,m,'cart',0,cap)[:7])
            vals=[groups[k] for k in variants]
            draw(ax,[mean(r[col] for r in v) for v in vals],[scores(v) for v in vals],m)
        ax.set_xlabel(title)
        if col=='nodes':
            ax.set_xscale('log',base=2)
            ax.set_xlabel(title+' (log₂ scale)')
        ax.set_ylabel('Top-1 accuracy (%)')
        ax.set_ylim(bottom=0)
    export(fig,out,2)
    fig,axes=deck(3)
    for ax,l in zip(axes[0],SITES):
        for m in METHODS:
            widths=sorted({k[5] for k in groups if k[:5]==fixed(l,m)[:5]})
            draw(ax,widths,[scores(groups[fixed(l,m,width=w)]) for w in widths],m)
        ax.set_title(f'Layer {l}')
        ax.set_xlabel('Hidden width')
        ref(ax)
    export(fig,out,3)
    fig,axes=deck()
    ax=axes[0,0]
    for m in METHODS:
        x=[mean(r['total_macs'] for r in groups[fixed(l,m)])/1e6 for l in LAYERS]
        draw(ax,x,by_layer(m,mlp),m)
    ax.set_xlabel('Single-token prediction at context 32 (million MACs)')
    ref(ax)
    export(fig,out,5)
    fig,axes=deck(2)
    for ax,col,title in zip(axes[0],('accuracy','ceiling'),('Observed accuracy','Top-L mass ceiling')):
        for m in METHODS:
            draw(ax,LAYERS,[[r[col]*100 for r in groups[fixed(l,m,*cart)]] for l in LAYERS],m)
        ax.set_title(title)
        ax.set_ylabel('Validation targets (%)')
        axis(ax)
    low,hi=zip(*(ax.get_ylim() for ax in axes[0]))
    for ax in axes[0]:
        ax.set_ylim(0,max(hi))
    export(fig,out,7)
    fig,axes=deck(2)
    for ax,mode in zip(axes[0],('prefill','decode')):
        def samples(m,l):
            return [t['median_us'] for t in timings if t['mode']==mode and t['method']==m
                    and t['layer']==l and (m=='FULL' or (t['width']==32 and t['k']==0
                    and t['d']==(0 if m=='RAW' else 32) and t['family'] in ('direct','mlp')))]
        for m in METHODS+('DIRECT',):
            ys=[samples(m,l) for l in SITES]
            if not all(ys):
                raise ValueError(f'Missing {m} {mode} latency')
            ax.plot(SITES,[mean(y) for y in ys],marker='o',label=NAMES[m],color=PALETTE[m])
        ax.axhline(mean(samples('FULL',-1)),color=PALETTE['FULL'],ls=':',label='Transformer')
        ax.set_title('Prefill' if mode=='prefill' else 'Single token')
        ax.set_ylabel('Complete latency (µs)')
        ax.set_xticks(SITES)
        ax.set_xlabel('MLP input layer')
        ax.set_ylim(bottom=0)
    export(fig,out,8)
    fig,axes=deck(2)
    for ax,keys,title in zip(axes[0],(('encoder_macs','hidden_macs'),('vocab_macs',)),
                             ('Extraction and hidden layer','Vocabulary projection')):
        labels=['Direct 32','TC 32 → 32','TC 64 → 32','Direct affine','TC 32 affine']
        items=[fixed(15,'RAW'),fixed(15,'TC'),(15,'TC',64,0,'mlp',32,'none',0),
               fixed(15,'RAW',*affine),fixed(15,'TC',*affine)]
        base=np.zeros(len(items))
        for col,c,name in zip(keys,['#1976ba','#c95a00'] if len(keys)==2 else ['#76349b'],
                              ['Encoder','Hidden'] if len(keys)==2 else ['Vocabulary']):
            x=np.array([groups[key][0][col]/1000 for key in items])
            ax.barh(labels,x,left=base,color=c,label=name)
            base+=x
        ax.set_title(title)
        ax.set_xlabel('Thousands of MACs')
    export(fig,out,9)


def render(bundle,rows,timings,ref):
    groups=group(rows)
    full=100*ref['full']['VAL']['accuracy']
    uni=100*ref['unigram']['VAL']['accuracy']
    n=len(ref['full']['VAL']['doc_accuracy'])
    boot=np.random.default_rng(661).multinomial(n,np.full(n,1/n),size=2000)/n
    records=[]
    minima={}
    summary=[]
    for k,v in groups.items():
        l,m,d,g,f,w,cap,limit=k
        a=scores(v)
        bits=np.array([np.unpackbits(np.frombuffer(bytes.fromhex(r['correct']),dtype=np.uint8))
                       for r in v]).reshape(5,n,32)
        if not np.allclose(bits.mean((1,2))*100,a,atol=1e-5):
            raise ValueError(f'Accuracy mismatch {k}')
        fields=dict(mean_pct=mean(a),sd_pp=stdev(a))
        if k==fixed(l,m) and m in METHODS:
            docs=bits.mean((0,2))*100
            ci=np.quantile(boot@docs,[.025,.975])
            fields.update(doc_low=ci[0],doc_high=ci[1])
            if m!='RAW':
                baseline=groups[fixed(l,'RAW')]
                raw=np.array([np.unpackbits(np.frombuffer(bytes.fromhex(r['correct']),dtype=np.uint8))
                              for r in baseline]).reshape(5,n,32)
                delta=docs-raw.mean((0,2))*100
                lo,hi=np.quantile(boot@delta,[.025,.975])
                fields.update(doc_delta_low=lo,doc_delta_high=hi)
        if f=='mlp' and d:
            for label,other in [('joint',(l,'DIRECT',d,g,'direct',w,'none',0)),
                                ('compute',(l,'COMPUTE',0,0,'compute',(576*d+w*(d+49152))//(576+49152),'none',0))]:
                diff=a-scores(groups[other])
                fields[label+'_delta_pp']=mean(diff)
                fields[label+'_sd_pp']=stdev(diff)
                fields[label+'_wins']=int((diff>0).sum())
        routes=[groups[k[:4]+(route,0,'none',0)] for route in ('affine','native')
                if k[:4]+(route,0,'none',0) in groups]
        for diff in MARGINS:
            target=full-diff
            passes=a>=target
            fields[f'passes_{diff}']=int(passes.sum())
            if routes and f in ('cart','mlp'):
                linear=np.array([scores(route)>=target for route in routes])
                fields[f'linear_{diff}']=('solvable' if max(linear.sum(1))>=4 else
                    'unmet' if all(r['converged'] for route in routes for r in route) else 'inconclusive')
                fields[f'nonlinear_only_{diff}']=[r['seed'] for r,ok in
                    zip(v,passes & ~linear.any(0)) if ok]
            if passes.sum()>=4 and f in ('mlp','cart'):
                key=(l,m,f,diff)
                size=w if f=='mlp' else mean(r['nodes'] for r in v)
                minima[key]=min(minima.get(key,float('inf')),size)
        records.extend(dict(r,kind='confirmation',**fields) for r in v)
    for refkey in ('full','unigram'):
        records.append(dict(ref[refkey]['VAL'],kind='reference',method=refkey,layer=-1))
    for l in LAYERS:
        records.append(dict(ref['projection'][str(l)]['VAL'],kind='reference',method='projection',layer=l))
    for k,size in sorted(minima.items()):
        l,m,f,j=k
        records.append(dict(layer=l,method=m,family=f,kind='minimum',margin_pp=j,minimum=size))
    records.extend(dict(t,kind='timing') for t in timings)
    columns=sorted(set().union(*(r.keys() for r in records)))
    with (bundle/'metrics.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=columns)
        writer.writeheader()
        for row in records:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v
                             for k,v in row.items()})
    for l in LAYERS:
        cell=[]
        for m in METHODS:
            a=scores(groups[fixed(l,m)])
            cell.append(f'{mean(a):.2f} ± {stdev(a):.2f}')
        def sizes(f):
            return ' / '.join(format(min(minima[(l,m,f,j)] for m in METHODS if (l,m,f,j) in minima),'.4g')
                              if any((l,m,f,j) in minima for m in METHODS) else 'UNMET' for j in MARGINS)
        summary.append('| '+ ' | '.join([str(l),*cell,sizes('mlp'),sizes('cart')])+' |')
    out=bundle/'figures'
    out.mkdir(exist_ok=True)
    with plt.style.context(STYLE):
        charts(groups,timings,out,full,uni)
    text=['# Transformer MLP inputs and true next-token prediction','',
          'Does a frozen dictionary improve an early exit beyond a direct probe or another trainable layer? '
          'SmolLM2-135M remains frozen. Each site is the normalized MLP input before that MLP runs. '
          'TinyStories validation uses one window per document with 32 observed next tokens and all 49,152 outputs. '
          'No TEST examples or transformer training targets enter this comparison.','',
          f'Full top-1 accuracy was {full:.3f}% and the training unigram reached {uni:.3f}%. '
          'Reliable success needs four of five paired seeds at one common setting. '
          f'The primary threshold is {full-1:.3f}%. Secondary thresholds are {full-2:.3f}% and {full-5:.3f}%.','']
    for f in ('mlp','cart'):
        for m in METHODS:
            counts=[sum((l,m,f,j) in minima for l in LAYERS) for j in MARGINS]
            text.append(f'- {NAMES[m]} {f.upper()} reached these thresholds at {counts[0]}, '
                        f'{counts[1]} and {counts[2]} of 30 layers respectively.')
    text+=['','## Layer summaries','',
           'Percent correct, mean ± sample SD over five paired seeds. Fixed MLP width 32, dense encoder width 32 '
           'where applicable. The last columns give descriptive minima across tested representations for the '
           'three targets in order, using mean realized nodes at one common CART cap. No layer was selected on VAL. '
           'A qualifying setting may already admit a linear solution. UNMET applies only to this grid.','',
           '| Layer | Direct | SAE | TC | JOINT | Random | MLP width | CART nodes |','|---|---|---|---|---|---|---|---|',*summary,
           '','## Interpretation','',
           'Plots show fixed development choices. The metric table reports minima in MLP width or mean CART nodes, plus every confirmed budget and seed, '
           'including failures. For fixed MLP panels doc_low and doc_high bound a 95% percentile interval '
           'over 2,000 document resamples of the seed mean. doc_delta fields compare against the paired direct MLP. '
           'These condition on the trained models. The same documents recur across layers. '
           'Check both native and fresh affine routes and convergence before attributing a gain to nonlinearity. '
           'Use matched controls before attributing a difference to dictionary training. '
           'A single corpus, short contexts and limited fitting data restrict interpretation. '
           'Compare the fixed accuracy gaps and full costs before deciding whether any exit merits further investigation.',
           '','## Figures','',
           'Layer indices start at zero. Accuracy plots use mean ± sample SD over five paired seeds. '
           'Differences use paired seeds. Fixed panels use dense width-32 encoders, MLP width 32 and 64-leaf caps unless varied.',
           '']
    captions=['Fresh heads and direct alternatives using identical positions.',
              'Positive differences favor extracted features at equal hidden width.',
              'Layer 15 with independent leaf and depth limits. Horizontal coordinates average realized sizes.',
              'Hidden width sweeps at three prespecified sites.',
              'Joint fit trains both layers end to end with supervision. Positive values favor frozen encoders.',
              'Executed prefix plus encoder, hidden and vocabulary MACs. Other operations remain separate.',
              'Positive differences favor the nonlinear head on the same representation.',
              'Top-L empirical target mass uses realized leaf counts after locking. This is a ceiling.',
              'Mean of per-run median wall times on the fixed first validation window. Timing quartiles are in metrics.csv. Single-token calls do not establish a generation speedup.',
              'Layer 15 incremental dense arithmetic. Separate horizontal scales distinguish extraction and vocabulary cost.']
    for stem,cap in zip(STEMS,captions,strict=True):
        text.extend([f'![{stem}](figures/{stem}.png)',f'[PDF](figures/{stem}.pdf) · {cap}',''])
    (bundle/'SUMMARY.md').write_text('\n'.join(text)+'\n')
