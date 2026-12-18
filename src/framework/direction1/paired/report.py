"""Locked evaluation of ground-truth T2 programs on frozen representations."""
import json
import numpy as np
from matplotlib.lines import Line2D

from ..minimal_cart.report import plt, STYLE, COLORS
from .analysis import summarize, metrics, associations, STATUS, LEARN, COMMON

STEMS = ['mlp-width','cart-nodes','cart-depth','minimum-mlp','minimum-cart','families',
         'recovery-mlp','recovery-cart','linear-size','encoder-width','matched-random','summary']
FOCUS = [('RAW',27,0),('L1',9,0),('L2',3,0),('TC',11,8),('TC',23,17),('JOINT',34,26),
         ('SAE',34,26),('Random',11,8),('Random',23,17),('Random',34,26)]
COLOR = {m:COLORS[m.lower()] for m in LEARN}
PALETTE = ['#222222','#048472','#996114','#b15310','#ca3265','#76349b','#1976ba',
           '#495a72','#647d55','#66859c']
NAMES = ['RAW','Oracle L1','Oracle L2']+[f'{m} {d} · K{k}' for m,d,k in FOCUS[3:]]
LABEL = {'mlp':'Hidden width','cart':'Mean total nodes'}
TICKS = [1,2,4,6,8,12,16,24,32,48,64]


def legend(fig,n=3):
    fig.legend(loc='lower center',ncol=n,fontsize=16,columnspacing=1.3)


def reference(ax):
    ax.axhline(99,color='#777777',ls='--',lw=1.5,zorder=0)
    ax.set_ylabel('Accuracy (%)')


def curves(cells,axis):
    mlp = axis=='hidden'
    fig,axes = plt.subplots(1,2,figsize=(17,8),sharey=True)
    for ax,ids,title in zip(axes,([0,1,2,3,4],[5,6,7,8,9]),('Controls and supervised TC','JOINT, SAE and random controls')):
        ax.set_title(title)
        for j,i in enumerate(ids):
            c = cells[FOCUS[i]]
            group = [p for p in c['points'].values() if p['f']==('mlp' if mlp else 'cart')]
            group.sort(key=lambda p:p[axis])
            ax.errorbar([p[axis] for p in group],[100*p['avg'] for p in group],
                        yerr=[100*p['sd'] for p in group],xerr=None if mlp else [p[axis+'_sd'] for p in group],
                        marker='os^Dv'[j],ms=6,ls='none',capsize=2,elinewidth=1.2,color=PALETTE[i],label=NAMES[i])
        if mlp:
            ax.set_xscale('log',base=2)
            ax.set_xticks([1,2,4,8,16,32,64],[1,2,4,8,16,32,64])
        elif axis=='nodes':
            ax.set_xscale('symlog',linthresh=2)
        ax.set_xlabel({'nodes':'Realized nodes','depth':'Realized depth','hidden':'Hidden width'}[axis])
        reference(ax)
    axes[1].set_ylabel('')
    fig.subplots_adjust(bottom=.31,top=.85)
    legend(fig,4)
    return fig


def minima(cells,f):
    fig,ax = plt.subplots(figsize=(14,8))
    for i,key in enumerate(FOCUS):
        c = cells[key]
        p = c[f+'_point']
        if p:
            ax.scatter(c[f],i,s=150,c=PALETTE[i])
            if f=='cart':
                ax.errorbar(c[f],i,xerr=p['nodes_sd'],color=PALETTE[i],fmt='none')
            val = f"{c[f]:g}   ({p['passes']}/5)"
        else:
            val = 'Unmet'
        ax.text(1.02,i,val,transform=ax.get_yaxis_transform(),va='center',fontsize=16)
    ax.set_yticks(range(len(FOCUS)),NAMES)
    ax.set_ylim(len(FOCUS)-.4,-.6)
    ax.set_xlabel(LABEL[f])
    ax.set_title('Smallest tested reliable '+('MLP' if f=='mlp' else 'CART')+'  ·  ≥99% on four of five seeds')
    if any(cells[k][f] for k in FOCUS):
        ax.set_xscale('log',base=2)
        if f=='mlp':
            ax.set_xticks(TICKS,TICKS)
    return fig


def families(cells):
    fig,ax = plt.subplots(figsize=(14,8))
    for i,(f,label,col) in enumerate([('linear','Logistic','#454545'),('cart','CART · 64 leaves','#bc590d'),
                                      ('mlp','MLP · width 8','#1668a2')]):
        g = [cells[k]['points'][f,COMMON[f]] for k in FOCUS]
        ax.errorbar([p['avg']*100 for p in g],np.arange(len(FOCUS))+.2*(i-1),
                    xerr=[100*p['sd'] for p in g],fmt='os^'[i],label=label,color=col)
    ax.axvline(99,color='#777777',ls='--')
    ax.set_yticks(range(len(FOCUS)),NAMES)
    ax.invert_yaxis()
    ax.set_title('Ground-truth accuracy at fixed downstream budgets')
    ax.set_xlabel('Accuracy (%)')
    fig.subplots_adjust(bottom=.22)
    legend(fig)
    return fig


def scatter(cells,feature,program):
    fig,axes = plt.subplots(1,2,figsize=(16,7))
    for j,ax in enumerate(axes):
        f = program or ('mlp','cart')[j]
        fixed = bool(program and j)
        target = f+'_fixed' if fixed else f
        group = [c for c in cells.values() if c['method'] in LEARN and c['width']<512 and c[target] is not None and (feature!='linear_fixed' or c['points']['linear','logistic']['valid'])]
        for c in group:
            m = c['method']
            factor = 1 if feature=='width' else 100
            x = factor*c[feature]
            y = c[target]*(100 if fixed else 1)
            ax.scatter(x,y,s=85,color=COLOR[m],alpha=.82,marker='oX^'[STATUS.index(c['linear_status'])])
        if not group:
            ax.text(.5,.5,'No qualifying configurations',transform=ax.transAxes,ha='center',fontsize=16)
        if fixed:
            reference(ax)
            ax.set_title('MLP width 8' if f=='mlp' else 'CART · 64 leaves')
        else:
            ax.set_title(f'Smallest reliable {f.upper()}  ·  {len(group)}/48')
            ax.set_ylabel(LABEL[f])
            if group:
                ax.set_yscale('log',base=2)
                if f=='mlp':
                    ax.set_yticks(TICKS,TICKS)
        ax.set_xlabel({'width':'Encoder width','linear_fixed':'Logistic accuracy (%)',
                       'l1_matched':'Matched L1 recovery (%)'}[feature])
        if feature=='width':
            ax.set_xticks([9,11,23,34])
    handles = [Line2D([],[],marker='o',ls='none',color=COLOR[m],label=m) for m in LEARN]
    handles += [Line2D([],[],color='#444444',ls='none',marker=t,label=l)
                for t,l in zip('oX^',['Linear unmet','Linear pass','Inconclusive'])]
    fig.subplots_adjust(bottom=.25,wspace=.3)
    fig.legend(handles=handles,loc='lower center',ncol=6,fontsize=15)
    return fig


def paired(cells):
    fig,axes = plt.subplots(1,2,figsize=(17,9),sharey=True)
    for ax,f,title in zip(axes,['mlp','cart'],['MLP width 8','CART · 64 leaves']):
        ax.set_title(title)
        ax.axvline(0,color='#676767',ls='--')
        labels = []
        for i,d in enumerate((9,11,23,34)):
            for j in range(4):
                k = (d*j+2)//4
                labels.append(f'{d} · '+(f'K{k}' if k else 'ReLU'))
                for p,m in enumerate(LEARN):
                    c = cells[m,d,k]
                    ax.errorbar(c[f+'_delta']*100,4*i+j+.22*(p-1),xerr=c[f+'_delta_sd']*100,
                                fmt='os^'[p],ms=6,elinewidth=1.3,color=COLOR[m],
                                label=m if not (i or j) and f=='mlp' else None)
        ax.set_yticks(range(16),labels,fontsize=15)
        ax.set_xlabel('Learned − paired random (pp)')
    axes[0].invert_yaxis()
    fig.subplots_adjust(bottom=.2)
    legend(fig)
    return fig


def heat(cells):
    fig,axes = plt.subplots(1,2,figsize=(17,13),sharey=True)
    labels = [(m,j) for m in ('SAE','TC','JOINT','Random') for j in range(4)]
    labels += [('Matched-'+m,0) for m in LEARN]
    for ax,f in zip(axes,['mlp','cart']):
        arr = np.full((len(labels),5),np.nan)
        for i,(m,g) in enumerate(labels):
            for j,d in enumerate((9,11,23,34,512)):
                v = cells[m,d,(g*d+2)//4][f]
                if v is not None:
                    arr[i,j] = v
        scaled = np.log2(arr)
        ax.grid(False)
        ax.set_facecolor('#eeeeee')
        ax.imshow(scaled,cmap='Blues',aspect='auto',vmin=0,vmax=max(1,np.nanmax(scaled,initial=1)))
        for (i,j),v in np.ndenumerate(arr):
            ax.text(j,i,'—' if np.isnan(v) else f'{v:g}',ha='center',va='center',fontsize=14,
                    color='white' if scaled[i,j]>.58*ax.images[0].norm.vmax else '#202020')
        ax.axvline(3.5,color='#655643',lw=2)
        ax.set_xticks(range(5),['9','11','23','34','512*'])
        ax.set_xlabel('Encoder width')
        ax.set_yticks(range(len(labels)),[m+' '+('ReLU','25%','50%','75%')[g] for m,g in labels],fontsize=15)
        ax.set_title('MLP · hidden width' if f=='mlp' else 'CART · mean nodes')
    fig.suptitle('Smallest tested reliable program  ·  — unmet  ·  * unrestricted diagnostic',y=.96)
    return fig


def summary(cells):
    lines = ['# Does feature quality simplify recursive majority?','',
             'True-label T2 readouts share FIT examples. TUNE selects regularization and checkpoints. '
             'WIDTH controls development refinement. STUDENT_VAL assesses locked confirmations. '
             'These validation splits have prior exposure. TEST and challenges remain sealed. '
             'The frozen encoder, gate, input centering and pairing come from Phase 3. '
             'Only readouts are fitted. Phase 2.1 used more training examples.','',
             '## Reliable outcomes','',
             'One setting must meet 99% on at least four of five seeds. The exact criterion requires 100%, '
             'including the entire reduced oracle domain where applicable. '
             'Each minimum is the smallest tested qualifying width or mean realized node count. '
             'A missing size is unmet. Untested gaps and optimization failures prevent lower-bound claims.','',
             '| Constrained encoder | Settings | Linear pass | MLP pass | CART pass | Linear unmet + MLP pass | Linear unmet + CART pass |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for m in (*LEARN,'Random'):
        g = [c for c in cells.values() if c['method']==m and c['width']<512]
        counts = [sum(c['linear_status']==STATUS[1] for c in g)]
        counts += [sum(c[f] is not None and (not restrict or c['linear_status']==STATUS[0])
                       for c in g) for restrict in (False,True) for f in ('mlp','cart')]
        lines.append(f'| {m} | {len(g)} | '+' | '.join(map(str,counts))+' |')
    lines += ['', 'A linear pass uses one common valid native, ridge or logistic route. '
              'Without a pass, failed selected linear optimization is inconclusive. '
              'Reliable nonlinear qualification and an unmet linear criterion are necessary for the main comparison. '
              'Check the paired misses below and compare the RAW baseline independently. '
              'Encoder width is not total cost. Neither alignment nor downstream size establishes end-to-end savings.','',
              '## Paired evidence','',
              'The [seed-level table](metrics.csv) includes mean accuracy, sample SD, passing counts, '
              'readout convergence, tested gaps, exact outcomes, tree caps and realized complexity. '
              'The best mean at any confirmed setting is descriptive only. No model is selected on STUDENT_VAL. '
              'Reference representations repeat the same feature map across seeds. '
              'Convergence flags are heuristics, and paired encoder and program seeds do not identify independent effects.','',
              'For each minimum, parentheses give successful seeds out of five. The final columns give '
              'successes among seeds where every linear route was valid and below threshold. '
              'A zero denominator means no such seeds.','',
              '| Representation | MLP width | CART nodes | Depth cap | MLP on misses | CART on misses |',
              '|---|---:|---:|---:|---:|---:|']
    for key,name in zip(FOCUS,NAMES):
        c = cells[key]
        vals,passes = [],[]
        for f in ('mlp','cart'):
            p = c[f+'_point']
            vals.append(f"{c[f]:g} ({p['passes']}/5)" if p else 'UNMET')
            n = sum(c['failures'])
            passes.append(f"{sum(a and b for a,b in zip(c['failures'],p['ok']))}/{n}" if p else '—')
        lines.append('| '+name+' | '+' | '.join(vals+[str(c['depth_cap'] or 'UNMET')]+passes)+' |')
    return lines+['']+associations(cells)


def report(raw,bundle):
    cells = summarize(json.loads((raw/'records.json').read_text()))
    out = bundle/'figures'
    out.mkdir(exist_ok=True,parents=True)
    metrics(cells,bundle/'metrics.csv')
    lines = summary(cells)+['## Figures','',
        'Curve points show five paired means ± sample SD. Error bars may exceed 100%. '
        'Dashed accuracy references mark 99%. Both CART cap families and unrestricted trees appear, '
        'including coincident points. Scatters summarize configurations and omit unmet sizes. '
        'The table retains all seed values. K is the requested number active.','']
    charts = [
        (curves,('hidden',),'Confirmed widths only, on a logarithmic axis.'),
        (curves,('nodes',),'Nodes include leaves. The horizontal axis uses a symmetric logarithmic scale.'),
        (curves,('depth',),'Horizontal errors give the SD of realized depths.'),
        (minima,('mlp',),'Each width is shared by all five replicas.'),
        (minima,('cart',),'Nodes vary by replica at the same cap. Bars show sample SD.'),
        (families,(),'The logistic route represents the linear baseline.'),
        (scatter,('l1_matched','mlp'),'L1 is Phase 3 one-to-one threshold recovery. The right panel includes unmet settings.'),
        (scatter,('l1_matched','cart'),'The right panel uses a fixed 64-leaf cap.'),
        (scatter,('linear_fixed',None),'Only valid logistic averages are shown. Other linear routes can also qualify.'),
        (scatter,('width','mlp'),'Input dimension can change the parameter count at the same hidden width.'),
        (paired,(),'Five paired differences ± sample SD in percentage points. Dense controls match learned activity. Sparse controls share K.'),
        (heat,(),'Darker cells indicate larger programs on independent logarithmic scales. Matched rows are dense random controls.')]
    for stem,(draw,args,caption) in zip(STEMS,charts,strict=True):
        with plt.style.context(STYLE):
            fig = draw(cells,*args)
            for ext in ('png','pdf'):
                fig.savefig(out/f'{stem}.{ext}',dpi=300)
            plt.close(fig)
        lines.extend([f'![{stem}](figures/{stem}.png)',f'[PDF](figures/{stem}.pdf) · {caption}',''])
    lines += ['## Configuration summary','',
              'Recovery and accuracy are percentages. Logistic is the fixed linear reference. '
              'Best is the larger nonlinear mean across all settings. E is encoder convergence count. '
              'Linear status considers every route. Exact sizes use the same reliability rule. '
              'The unrestricted width-512 rows are diagnostic.','',
              '| Input | Width | Gate | L1 | L2 | Logistic | MLP (passes) | Nodes (passes) | Depth cap | Exact MLP | Exact nodes | Best | Linear status | E |',
              '|---|---:|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|---:|']
    for (m,d,k),c in cells.items():
        vals = [m,str(d),f'K{k}' if k else 'ReLU' if m.startswith('Matched-') or m in (*LEARN,'Random') else 'Fixed']
        vals += [f'{100*c[key]:.2f}' for key in ('l1_matched','l2_matched','linear_fixed')]
        for f in ('mlp','cart'):
            p = c[f+'_point']
            vals.append(f"{c[f]:g} ({p['passes']}/5)" if p else 'UNMET')
        vals += [str(c[key] if c[key]!=None else 'UNMET') for key in ('depth_cap','mlp_exact','cart_exact')]
        vals += [f"{100*max(c['mlp_best_mean'],c['cart_best_mean']):.3f}",c['linear_status'],
                 '—' if c['converged']==None else str(round(5*c['converged']))]
        lines.append('| '+' | '.join(vals)+' |')
    (bundle/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
