"""Paired width profiles. Each panel uses one evaluation population."""
from collections import defaultdict
import numpy as np
from ..sd13.report import COLOR, STYLE, plt, save

STEMS = ("reranking", "verifier")
REPS = ("RAW", "MATCHED", "RANDOM", "TC", "JOINT")
NAMES = ("RAW · FIT", "RAW · TRAIN + FIT", "Random", "TC", "JOINT")
WIDTHS = (1,2,4,8,16,32,64,128)
TARGET = {"R":.53, "V":.74}
SITES = ("13","19","24","29","final")


def metric(row, task):
    return row["agreement"] if task=="R" else row["50"]["precision"]


def render(bundle,dev,full,lock):
    out = bundle/"figures"
    out.mkdir(exist_ok=True)
    groups = defaultdict(dict)
    for row in dev+full:
        phase = "VAL" if row["n"]==500000 else "SCREEN"
        g = groups[phase,row["site"],row["id"]]
        if row["seed"] in g:
            raise ValueError("Duplicate row")
        g[row["seed"]] = row
    palette = {**COLOR,"MATCHED":"#b04d73"}
    with plt.style.context(STYLE):
        for task,stem in zip(("R","V"),STEMS):
            fig,axes = plt.subplots(2,3,figsize=(20,11),sharey=True)
            fig.subplots_adjust(left=.075,right=.98,bottom=.13,top=.87,hspace=.36,wspace=.12)
            for ax,site in zip(axes.flat,SITES):
                phase = "VAL" if site in lock["sites"] else "SCREEN"
                panel = "Final residual" if site=="final" else "Layer "+site
                ax.set_title(panel+"  ·  "+phase,fontsize=22)
                ax.set_xscale("log",base=2)
                ax.set_xticks(WIDTHS,labels=WIDTHS)
                ax.axhline(100*TARGET[task],color="#48515a",ls=":",lw=2.4,zorder=1)
                for rep,name,marker,style in zip(REPS,NAMES,"o^sDX",("-","--","-.","-","--")):
                    series = [groups[phase,site,f"{rep}-mlp-{k}"] for k in WIDTHS]
                    if (len(series[0])!=(5 if phase=="VAL" else 1) or
                        any(set(a)!=set(series[0]) for a in series)):
                        raise ValueError("Incomplete widths")
                    y = np.array([[metric(a[s],task) for s in sorted(a)] for a in series])*100
                    ax.errorbar(WIDTHS,y.mean(1),y.std(1,ddof=1) if phase=="VAL" else None,
                                marker=marker,ms=8,ls=style,lw=2.6,capsize=4,label=name,color=palette[rep])
                ax.margins(x=.07,y=.10)
            axes[1,2].axis("off")
            handles,labels=axes[0,0].get_legend_handles_labels()
            axes[1,2].legend(handles,labels,loc="upper left",frameon=False,fontsize=18)
            axes[1,2].text(.04,.06,"VAL     Mean ± SD, five paired fits\nSCREEN     Development, one fit\nDotted line     %.0f%% target"%(100*TARGET[task]),
                           transform=axes[1,2].transAxes,fontsize=17,linespacing=1.6)
            fig.supylabel("Agreement (%)" if task=="R" else "Precision (%)",fontsize=22)
            fig.supxlabel("MLP hidden width (log₂ scale)",y=.035,fontsize=22)
            fig.suptitle("Reranking agreement with the dense model" if task=="R" else
                         "Verification precision at 50% forwarding",fontsize=26)
            save(fig,out,stem)
