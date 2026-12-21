"""Local write fidelity and actual transformer interventions, Phase 6.2A."""
from collections import defaultdict
import csv
import json
import textwrap
import numpy as np
from ..minimal_cart.report import plt, STYLE, COLORS

STEMS = ['feature-quality','decision-trees','small-mlps','replacement','tree-trace','feature-table']
METHODS = ['RAW','Random','SAE','TC','JOINT']
CAPS = [8,32,128,512]
WIDTHS = [8,16,32,64,128,256]
ACCENT = COLORS['tc']
SEEDS = [621301,621311,621321,621329,621341]


def save(fig,out,index):
    for ext in ['png','pdf']:
        fig.savefig(out/(STEMS[index]+'.'+ext),dpi=300)
    plt.close(fig)


def group(rows):
    g = defaultdict(list)
    for row in rows:
        key = row['method'].upper(),row['family'],row['width']
        g[key].append(row)
    for key,values in g.items():
        values.sort(key=lambda x:x['seed'])
        if [r['seed'] for r in values]!=SEEDS:
            raise ValueError(key)
    return dict(g)


def series(g,m,f,w=0,field='nmse'):
    return np.array([r[field] for r in g[m.upper(),f,w]],float)


def scatter(ax,x,v,color,marker,label=None):
    ax.errorbar(x,v.mean(),v.std(ddof=1),color=color,marker=marker,
                ms=12,capsize=6,label=label,linestyle='none')


def curves(g,out):
    for i,title in enumerate(['Affine reconstruction of the layer 13 write',
                              'One vector regression tree · 8,192 fitting positions',
                              'One hidden ReLU layer · write reconstruction',
                              'Next-token accuracy after replacing layer 13’s MLP']):
        fig,ax=plt.subplots(figsize=(15,7.8),layout='constrained')
        ax.set_title(title)
        if i!=3:
            ax.set_ylabel('Write NMSE · lower is better')
            ax.axhline(.10,color='#606060',ls='--',label='NMSE limit 0.10')
            ax.set_ylim(bottom=0,auto=True)
        else:
            ax.set_ylabel('Next-token accuracy (%)')
            for method,style,c in [('intact','-','#404040'),('zero',':','#952d38'),('mean','-.','#007373')]:
                ref=100*series(g,method,method,field='accuracy').mean()
                ax.axhline(ref,ls=style,color=c,label=f'{method.title()} {ref:.2f}%')
                if method=='intact':
                    ax.axhline(ref-1,ls='--',color='#737373',label='1 pp limit')
        for j,(m,marker) in enumerate(zip(METHODS,'os^DX')):
            color=COLORS[m.lower()]
            if i==0:
                scatter(ax,j-.08,series(g,m,'affine'),color,'o')
                if m in ('TC','JOINT'):
                    scatter(ax,j+.08,series(g,m,'native'),color,'D')
            elif i in (1,2):
                f,grid=('tree',CAPS) if i==1 else ('mlp',WIDTHS)
                x=[series(g,m,f,w,'nodes').mean() for w in grid] if i==1 else grid
                y=np.stack([series(g,m,f,w) for w in grid])
                ax.errorbar(x,y.mean(1),y.std(1,ddof=1),fmt=marker+'-',color=color,label=m,ms=10)
            else:
                for k,(f,w) in enumerate([('affine',0),('tree',512),('mlp',32),('mlp',256)]):
                    scatter(ax,k+.14*(j-2),100*series(g,m,f,w,'accuracy'),color,marker,m if not k else None)
        if i==0:
            for marker,label in [('o','Fresh ridge'),('D','Native write head')]:
                ax.plot([],[],marker,color='#383838',label=label)
            ax.set_xticks(range(5),METHODS)
            ax.set_xlabel('Representation')
        elif i in (1,2):
            ax.set_xscale('log',base=2)
            ax.set_xticks(x,[f'{a:g}' for a in x])
            ax.set_xlabel('Realized nodes' if i==1 else 'Hidden width')
        else:
            ax.set_xticks(range(4),['Fresh ridge','CART 512 leaves','MLP 32','MLP 256'])
            ax.set_xlabel('Replacement program')
        if i!=3:
            ax.set_ylim(bottom=0)
        fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',
                   ncols=5 if i==3 else 6,fontsize=16)
        fig.suptitle('SmolLM2-135M   ·   TinyStories validation   ·   mean ± sample SD over five paired seeds',
                     fontsize=16)
        save(fig,out,i)


def trace(t,out):
    split={n['id']:n for n in t['nodes']}
    pos={}
    leaves=[]
    def place(i,d):
        if i not in split:
            x=len(leaves)
            leaves.append(i)
        else:
            x=np.mean([place(split[i][k],d+1) for k in ('left','right')])
        pos[i]=(x,-d)
        return x
    place(0,0)
    path=t['path']
    active={x['node'] for x in path}|{t['leaf']}
    depth=-min(y for x,y in pos.values())
    height=depth+1
    notes=textwrap.wrap('Input   '+t['prefix']+'    ⟦'+t['current']+'⟧',95)
    notes+=['']
    for x in path:
        op='≤' if x['branch']=='left' else '>'
        notes.append(f"Node {x['node']}   ·   F{x['feature']} ({x['meaning']})     "
                     f"{x['value']:.5g} {op} {x['threshold']:.5g}    →    {x['branch']}")
    notes+=['',f"Leaf {t['leaf']}    ·    Squared error {t['sse']:.4g}    ·    Single-position normalized error {t['error']:.4g}",
            f"Next token    ·    Intact {t['intact']!r}    ·    Replacement {t['replaced']!r}    ·    Observed {t['target']!r}"]
    fig,(ax,txt)=plt.subplots(2,1,figsize=(18,height*1.15+.41*len(notes)+1),
                             height_ratios=[height*1.15,.41*len(notes)],layout='constrained')
    ax.set_title('Local TC · eight-leaf CART    |    Left if ≤ threshold, right otherwise')
    for i,(x,y) in pos.items():
        color=ACCENT if i in active else '#475667'
        if i in split:
            n=split[i]
            for j in [n['left'],n['right']]:
                u,v=pos[j]
                ax.plot([x,u],[y,v],color=ACCENT if j in active else '#98a4b0',lw=4 if j in active else 2)
            label=f"{i} · F{n['feature']}\n≤ {n['threshold']:.4g}"
        else:
            label=f'Leaf {i}'
        ax.text(x,y,label,ha='center',va='center',fontsize=16,color='white',
                bbox=dict(boxstyle='round,pad=.35',fc=color,ec='none'))
    ax.set(xlim=(-.6,len(leaves)-.4),ylim=(-depth-.5,.5))
    for a in (ax,txt):
        a.axis('off')
    txt.text(.03,.5,'\n'.join(notes),fontsize=17,va='center',linespacing=1.45,parse_math=False)
    save(fig,out,4)


def table(features,out):
    fig,ax=plt.subplots(figsize=(18,6))
    ax.axis('off')
    ax.set_title('Five local TC features · seed 621301 · validation checks')
    cells=[]
    for a in features:
        units=', '.join(str(n['id']) for n in a['neurons'])
        cells.append([a['id'],a['reason'],f"{100*a['frequency']:.1f}%",
                      textwrap.fill(a['meaning'],24),units,f"{a['delta_nmse']:+.5f}",
                      f"{a['control_delta_nmse']:+.5f}"])
    tab=ax.table(cellText=cells,colLabels=['ID','Selection','Active¹','Tentative cue','SwiGLU IDs¹',
                 'Δ NMSE','Control Δ'],bbox=[0,.10,1,.88],cellLoc='center',
                 colWidths=[.07,.19,.10,.21,.18,.125,.125])
    tab.auto_set_font_size(False)
    tab.set_fontsize(16)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#243548' if i==0 else ('#e2edf3' if i%2 else '#f3f6f9'))
        if i==0:
            cell.get_text().set_color('white')
        cell.get_text().set_parse_math(False)
    ax.text(0,0,'¹ SCREEN activity and top absolute correlations. Positive Δ means removing the feature increased native TC error.',
            fontsize=15)
    save(fig,out,5)


def render(bundle,rows,analysis):
    g=group(rows)
    out=bundle/'figures'
    out.mkdir(parents=True,exist_ok=True)
    fields=sorted(set().union(*(row.keys() for row in rows)))
    with (bundle/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in r.items()})
    with plt.style.context(STYLE):
        curves(g,out)
        trace(analysis['trace'],out)
        table(analysis['features'],out)
    lines=['# Replacing the layer 13 MLP in SmolLM2-135M','',
        'Can a local program reproduce the pre-residual write and preserve true next-token accuracy? '
        'Frozen weights and 3,125 fresh TinyStories windows give 100,000 validation positions. TEST stayed sealed. '
        'The replacement sees only the normalized MLP input. The original residual addition, suffix and vocabulary head remain intact.','',
        'Plots report means and sample SD across five paired seeds on the same documents. '
        'NMSE divides total squared write error by the error of the TRAIN-mean write. '
        'Qualification requires NMSE ≤ 0.10 and accuracy loss ≤ 1 percentage point jointly on four seeds at one setting. '
        'Direct neural controls see both training pools. Frozen features use TRAIN and fresh readouts use FIT. '
        'CART shares 8,192 FIT positions across methods and predicts a vector mean at each leaf.','',
        '## Smallest tested qualifying settings','',
        '| Representation | CART leaf cap | MLP width |','|---|---:|---:|']
    def passes(r):
        return r['nmse']<=.10 and r['loss_pp']<=1+1e-10
    for m in METHODS:
        def smallest(f,grid):
            return next((w for w in grid if sum(map(passes,g[m.upper(),f,w]))>=4),'UNMET')
        lines.append(f"| {m} | {smallest('tree',CAPS)} | {smallest('mlp',WIDTHS)} |")
    lines+=['','## Comparisons','']
    for stem,caption in zip(STEMS,[
        'Fresh ridge predicts the local write. Only TC and JOINT have native affine write heads.',
        'Each point uses one multi-output tree per seed. Realized nodes include leaves.',
        'All widths use one hidden ReLU layer. The pooled direct control receives supervised training in both stages.',
        'Fixed replacement programs at all input positions. Accuracy alone cannot establish local fidelity.',
        'The first TC seed and eight-leaf tree were fixed before evaluation. The trace follows the last input of the first validation story window.',
        'Ablation measures native TC dependence. Correlations and direction cosines do not identify causal roles in the original MLP.']):
        lines.extend([f'![{caption}](figures/{stem}.png)',caption+f' [PDF](figures/{stem}.pdf)',''])
    lines+=['## Token evidence','',
        'The five units and their candidate cues were selected on SCREEN. Brackets highlight the current token. '
        'Each case lists a held-out activation and story index. Direction cosines compare decoded vectors. '
        'Contribution cosines include their activations across positions.','']
    for a in analysis['features']:
        lines.extend([f"### F{a['id']} · {a['meaning']}",'',a['heldout']+'.',''])
        lines.extend('- Strong · '+s for s in a['high'])
        lines.extend(['- Low · '+a['low'],'',
            f"Removing this feature changed write NMSE by {a['delta_nmse']:+.6f}. "
            f"Removing activity-matched F{a['control']} changed NMSE by {a['control_delta_nmse']:+.6f}.",'',
            '| SwiGLU unit | SCREEN r | VAL r | Direction cosine | Contribution cosine |','|---:|---:|---:|---:|---:|'])
        for n in a['neurons']:
            lines.append(f"| {n['id']} | {n['r']:.3f} | {n['heldout_r']:.3f} | {n['direction_cosine']:.3f} | {n['contribution_cosine']:.3f} |")
        lines.append('')
    lines+=['## Complete intervention grid','',
        'Cross-entropy changes use nats per token. Agreement uses the intact top prediction. '
        'Repeated identical baseline values have no between-seed variability.','',
        '| Program | NMSE ± SD | Accuracy (%) ± SD | Loss (pp) | Δ CE | Agreement (%) | Joint passes |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for key,v in sorted(g.items()):
        def avg(field,scale=1):
            return np.mean([x[field]*scale for x in v])
        def pm(field,scale=1):
            return f"{avg(field,scale):.4f} ± {np.std([x[field]*scale for x in v],ddof=1):.4f}"
        lines.append(f"| {v[0]['name']} | {pm('nmse')} | {pm('accuracy',100)} | {avg('loss_pp'):.3f} | "
                     f"{avg('ce_change'):+.4f} | {avg('agreement',100):.3f} | {sum(map(passes,v))}/5 |")
    lines+=['','## Limits and decision','',
        'These are tested sizes at one layer, one corpus and one tree fitting budget. '
        'Inspect the paired affine and joint-training controls before attributing a difference to nonlinear feature use. '
        'Unresolved training and missed thresholds cannot establish impossibility. Review these results with Rana before any replication.','']
    (bundle/'SUMMARY.md').write_text('\n'.join(lines))
