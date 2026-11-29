"""Regenerate the paper's data plots from the release tables.

Example:
    python manuscript/tools/make_figures_v2.py --tables path/to/generated/tables --output-dir path/to/figures

Requires NumPy, pandas, Matplotlib and Latin Modern Roman. Point --font-dir at
the Latin Modern OpenType directory if the fonts are unavailable via kpathsea.
All manuscript figures, including H1, are generated in the output directory.
"""
import argparse
from pathlib import Path
import json
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib.transforms import ScaledTranslation
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STYLES = json.loads((HERE/"figure_styles.json").read_text(encoding="utf-8"))

WIDTH, HEIGHT = 483.69687/72.27, 4.03
MODELS = ["QSVM-ZZ", "QSVM-Angle", "VQC-L4", "VQC-ZZ-L4", "RBF-SVM"]
MARK_N = [8, 32, 128, 512]
PANELS = {"hidden_manifold": ("Hidden Manifold", "HM"), "two_curves": ("Two Curves", "TC"),
          "magic": ("MAGIC", "MAGIC"), "adhoc_zz": ("Ad-hoc ZZ", "ADHOC")}
FULL = 483.69687/72.27
DS = list(PANELS)
KERNELS = ["QSVM-ZZ","QSVM-Angle","QKRR-ZZ","QKRR-Angle"]
EXTRA = {"Family":("#1B599F","o","-"),"Encoding":("#CA7724","D","--"),
         "Depth gain":STYLES["VQC-L4"],"Readout":STYLES["VQC-L1-AllZ"],
         "Depth after readout":STYLES["VQC-ZZ-L4"]}
SCALE = [
    ("#1B599F","o","-"),("#4697D5","s","--"),("#664ECB","D","-."),
    ("#7C2262","^",":"),("#ECA62B","v","--"),
]


def direct_labels(ax, endpoints, d):
    rows = sorted(endpoints, key=lambda r:r[2])
    targets = np.array([r[2] for r in rows])
    for i in range(1, len(targets)):
        targets[i] = max(targets[i], targets[i-1] + .040)
    ceiling = .98 if d == 4 else .96
    if targets[-1] > ceiling:
        targets -= targets[-1] - ceiling
    for (model,x,y,color), target in zip(rows,targets):
        ax.annotate(model, (x,y), xycoords="data",
                    xytext=(1.14, target), textcoords=ax.get_yaxis_transform(),
                    fontsize=7.3, color=color, va="center", ha="left",
                    arrowprops={"arrowstyle":"-", "color":color, "lw":.55,
                                "shrinkA":2, "shrinkB":1.5},
                    annotation_clip=False)


def draw(data):
    fig, axes = plt.subplots(2,4,figsize=(WIDTH,HEIGHT),sharex=True,sharey=True)
    fig.subplots_adjust(left=.094,right=.823,bottom=.203,top=.891,wspace=.19,hspace=.20)
    for i,d in enumerate([4,8]):
        for j,(ds,(label,_)) in enumerate(PANELS.items()):
            ax = axes[i,j]
            endpoints = []
            for order,model in enumerate(MODELS):
                s = data[(data.dataset==ds) & (data.d==d) & (data.model==model)].sort_values("N")
                if s.empty:
                    continue
                n, y = s.N.to_numpy(), s.test_auc_median.to_numpy()
                color, marker, style = STYLES[model]
                at = np.flatnonzero(np.isin(n,MARK_N))
                ax.fill_between(n,s.test_auc_q1,s.test_auc_q3,color=color,alpha=.105,lw=0,zorder=1)
                line, = ax.plot(n,y,linestyle=style,color=color,marker=marker,markevery=at.tolist(),
                                markeredgecolor="white",markeredgewidth=.48,label=model,zorder=3+order/10)
                endpoints.append((model,n[-1],y[-1],color))
            ax.set_xscale("log",base=2)
            ax.set_xlim(7,1120)
            ax.set_ylim(.45,1.02)
            ax.yaxis.set_major_locator(FixedLocator([.5,.6,.7,.8,.9,1]))
            ax.xaxis.set_major_locator(FixedLocator(MARK_N))
            ax.set_xticklabels([str(n) for n in MARK_N])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.axhline(.5,color="#777777",lw=.55,ls=":",zorder=2)
            if i==0:
                ax.set_title(label,pad=8,fontweight="bold")
            if j==0:
                ax.set_ylabel(f"Test AUC, $d={d}$")
            if j==3 and i==0:
                direct_labels(ax,endpoints,d)
            if j==3 and i==1:
                direct_labels(ax,[p for p in endpoints if p[0]=="QSVM-ZZ"],d)
                ax.text(1.08,.49,"All other models\nnear chance (0.5)",
                        transform=ax.get_yaxis_transform(),ha="left",va="center",fontsize=7.3)
    for y, letter in [(.930,"a"),(.53,"b")]:
        fig.text(.035,y,f"({letter})",fontsize=9.5,weight="bold")
    fig.text(.466,.114,"Training samples $N$",ha="center",fontsize=8.5)
    handles = {line.get_label():line for line in axes[0,3].lines if line.get_label() in MODELS}
    fig.legend([handles[m] for m in MODELS],MODELS,loc="lower center",ncol=5,
               bbox_to_anchor=(.5,.018),frameon=False,fontsize=7.5)
    return fig


def style(model):
    return EXTRA[model] if model in EXTRA else STYLES[model]


def curve(fid, ax, s, model, xcol, ycol, bounds=None, *, mark=None, whiskers=False, custom=None):
    color,marker,linestyle = custom or style(model)
    x,y = s[xcol].to_numpy(float),s[ycol].to_numpy(float)
    assert len(x) and np.isfinite(y).all()
    at = np.flatnonzero(np.isin(x,mark)) if mark is not None else np.arange(len(x))
    lo=hi=None
    if bounds:
        lo,hi = (s[c].to_numpy(float) for c in bounds)
        if whiskers:
            ax.vlines(x,lo,hi,color=color,lw=.65,alpha=.8,zorder=2)
        else:
            ax.fill_between(x,lo,hi,color=color,alpha=.11,lw=0,zorder=1)
    line,=ax.plot(x,y,marker=marker,linestyle=linestyle,color=color,markevery=at.tolist(),
                  markeredgecolor="white",markeredgewidth=.4,label=model,zorder=3)
    return line


def forest(fid, ax, model, src, col, lo, hi, level, *, sign=1, vertical=False):
    color,marker,_=style(model)
    r=src.iloc[0]
    value=sign*r[col]
    ends=sorted([sign*r[lo],sign*r[hi]])
    if vertical:
        ax.vlines(level,*ends,color=color,lw=.72)
        line,=ax.plot(level,value,marker=marker,ms=4.2,color=color,mec="white",mew=.4,ls="none",zorder=4)
    else:
        ax.hlines(level,*ends,color=color,lw=.72)
        line,=ax.plot(value,level,marker=marker,ms=4.2,color=color,mec="white",mew=.4,ls="none",zorder=4)


def panel(ax, text, *, x=.01, y=1.10):
    ax.text(x,y,text,transform=ax.transAxes,fontweight="bold",fontsize=9)


def key(fig, styles, *, ncol=5, y=.014):
    handles=[Line2D([0],[0],color=c,marker=m,ls=ls,mec="white",mew=.4) for c,m,ls in styles.values()]
    fig.legend(handles,list(styles),loc="lower center",bbox_to_anchor=(.5,y),
               ncol=ncol,frameon=False,fontsize=7.5,columnspacing=1.15,handlelength=2.6)


def columns(axes):
    for ax,ds in zip(axes[0],DS):
        ax.set_title(PANELS[ds][0],fontweight="bold",pad=7)


def log_n(ax):
    ax.set_xscale("log",base=2)
    ax.set_xlim(7,1120)
    ax.set_xticks(MARK_N,[str(n) for n in MARK_N])
    ax.xaxis.set_minor_locator(NullLocator())


def shared_range(df, lo, hi, ref=0, pad=.06):
    a=min(ref,df[lo].min())
    b=max(ref,df[hi].max())
    return a-pad*(b-a),b+pad*(b-a)


def scientific_y(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}".replace("e-0","e-").replace("e+0","e")))


def save(fid, fig, stem):
    path=OUT/stem
    fig.savefig(path,metadata={"CreationDate":None})
    plt.close(fig)


def learning(fid, models, metric, tables, stem, *, limits=None):
    df=pd.concat([table(fid,t) for t in tables]).query("model in @models")
    w=FULL
    fig,axes=plt.subplots(2,4,figsize=(w,4.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.98,bottom=.21,top=.89,wspace=.19,hspace=.21)
    columns(axes)
    ref=.5 if metric=="test_auc" else 0
    if limits is not None:
        assert df[metric+"_q1"].min()>=limits[0] and df[metric+"_q3"].max()<=limits[1]
    for i,d in enumerate([4,8]):
        for j,ds in enumerate(DS):
            ax=axes[i,j]
            for model in models:
                s=df.query("dataset==@ds and d==@d and model==@model").sort_values("N")
                if not s.empty:
                    curve(fid,ax,s,model,"N",metric+"_median",(metric+"_q1",metric+"_q3"),mark=MARK_N)
            log_n(ax)
            ax.set_ylim(limits or shared_range(df,metric+"_q1",metric+"_q3",ref))
            ax.axhline(ref,color=".45",ls=":",lw=.55,zorder=2)
            if j==0:
                ax.set_ylabel(("Train–test AUC gap" if fid=="1b" else "Test AUC")+f"\n$d={d}$")
                panel(ax,["(a)","(b)"][i],x=-.37,y=1.06)
    fig.text(.54,.125,"Training samples $N$",ha="center")
    key(fig,{m:style(m) for m in models},ncol=5 if len(models)==5 else 4)
    save(fid,fig,stem)


def figure2():
    fid="2"
    a2=table(fid,"fig2a_family_vs_encoding")
    depth=table(fid,"fig2b_depth_gain")
    split=table(fid,"fig2b_R6_split").query("model_a=='VQC-L1-AllZ' or model_b=='VQC-L1-AllZ'")
    fig,(a,b)=plt.subplots(2,1,figsize=(FULL,7.15),gridspec_kw={"height_ratios":[3.5,2]})
    fig.subplots_adjust(left=.245,right=.965,bottom=.124,top=.94,hspace=.56)
    a.axvspan(-.02,.02,color=".89",zorder=0)
    a.axvline(0,color=".40",lw=.55)
    labels=[]; y=0
    kinds=["family, angle encoding","family, ZZ encoding","encoding, VQC","encoding, QSVM"]
    names=["Angle family","ZZ family","VQC encoding","QSVM encoding"]
    for (ds,d),g in a2.groupby(["dataset","d"],sort=False):
        a.text(-.03,-y,PANELS[ds][0]+f" · d={d}",transform=a.get_yaxis_transform(),ha="right",
               va="center",fontsize=7.7,weight="bold")
        y+=.85
        for kind,label in zip(kinds,names):
            r=g[g.kind.eq(kind)]
            if r.empty: continue
            fam=kind.startswith("family")
            forest(fid,a,"Family" if fam else "Encoding",r,"median_diff","ci95_lo","ci95_hi",-y,sign=-1 if fam else 1)
            labels.append((-y,label))
            y+=1
        y+=.38
    a.set_yticks([p for p,_ in labels],[s for _,s in labels])
    a.set_ylim(-y+.05,.65); a.set_xlabel("Paired AULC difference")
    a.grid(axis="y",visible=False); panel(a,"(a)")
    for i in range(len(depth)):
        forest(fid,b,"Depth gain",depth.iloc[[i]],"depth_gain_median","ci95_lo","ci95_hi",i)
    for i,r in enumerate(split.itertuples()):
        kind="Readout" if r.model_a=="VQC-L1-AllZ" else "Depth after readout"
        forest(fid,b,kind,split.iloc[[i]],"median_diff","ci95_lo","ci95_hi",len(depth)+i)
    b.axvline(0,color=".4",lw=.55)
    b.set_yticks(range(len(depth)+2),list(depth.panel)+["TC d=4 · readout","TC d=4 · L4 − L1-AllZ"])
    b.invert_yaxis(); b.set_xlabel("Paired AULC gain"); b.grid(axis="y",visible=False); panel(b,"(b)")
    for ax,names in [(a,["Family","Encoding"]),(b,["Depth gain","Readout","Depth after readout"])]:
        handles=[Line2D([],[],color=style(m)[0],marker=style(m)[1],ls="none",markersize=4.2) for m in names]
        anchor_transform = ax.transAxes
        if ax is b:
            # The new final label narrows the legend by 4.734375 pt in the
            # established font. Keep the original marker and text positions.
            anchor_transform += ScaledTranslation(-2.3671875 / 72, 0, fig.dpi_scale_trans)
        ax.legend(handles,[m if m!="Depth after readout" else "L4 − L1-AllZ" for m in names],
                  loc="upper center",bbox_to_anchor=(.5,-.18 if ax is a else -.35), bbox_transform=anchor_transform,
                  ncol=len(names),frameon=False,fontsize=7.5)
    save(fid,fig,"family_vs_encoding_and_depth.pdf")


def classical_forest(fid, sub, models):
    a3=table(fid,"fig3a_quantum_minus_best_classical_AULC")
    ordinary=[(ds,d) for ds in DS[:3] for d in [4,8]]
    for ix,panels in enumerate([ordinary,[("adhoc_zz",4),("adhoc_zz",8)]]):
        ax=sub[ix]
        for i,(ds,d) in enumerate(panels):
            for j,m in enumerate(models):
                s=a3.query("dataset==@ds and d==@d and model==@m")
                if len(s):
                    forest(fid,ax,m,s,"median_diff","ci_lo","ci_hi",i+(j-(len(models)-1)/2)*.18,vertical=True)
        ax.axhspan(-.01,.01,color=".89",zorder=0); ax.axhline(0,color=".4",lw=.55)
        ax.set_xticks(range(len(panels)),[f"{PANELS[ds][1]}\n$d={d}$" for ds,d in panels])
        ax.set_xlim(-.52,len(panels)-.48); ax.grid(axis="x",visible=False)
        if ix==0: ax.set_ylabel("Paired AULC\ndifference"); panel(ax,"(a)")
        elif fid=="A3": panel(ax,"(b)")


def figure3():
    fid="3"
    b3=table(fid,"fig3b_quantum_minus_best_classical_at_each_N")
    per_n=["QSVM-ZZ","QSVM-Angle","VQC-ZZ-L4"]
    main_models=["QSVM-ZZ","QSVM-Angle","VQC-L4","VQC-ZZ-L4"]
    fig=plt.figure(figsize=(FULL,6.4))
    top=fig.add_gridspec(1,2,left=.115,right=.88,bottom=.72,top=.93,wspace=.32,width_ratios=[3,1.1])
    classical_forest(fid,[fig.add_subplot(top[i]) for i in range(2)],main_models)
    for ax in fig.axes:
        if ax is fig.axes[1]:
            ax.text(.5,1.11,"Ad-hoc ZZ",transform=ax.transAxes,ha="center",fontsize=8)
    g=fig.add_gridspec(2,4,left=.115,right=.84,bottom=.17,top=.535,hspace=.14,wspace=.24)
    axs=np.array([[fig.add_subplot(g[i,j]) for j in range(4)] for i in range(2)])
    selected=b3[b3.model.isin(per_n)]
    limits=shared_range(selected,"ci95_lo","ci95_hi")
    for i,d in enumerate([4,8]):
        for j,ds in enumerate(DS):
            ax=axs[i,j]; ends=[]
            for model in per_n:
                s=selected.query("dataset==@ds and d==@d and model==@model").sort_values("N")
                if s.empty: continue
                line=curve(fid,ax,s,model,"N","median_diff",("ci95_lo","ci95_hi"),mark=MARK_N)
                ends.append((model,s.N.iloc[-1],s.median_diff.iloc[-1],line.get_color()))
            log_n(ax); ax.set_ylim(limits)
            ax.axhspan(-.01,.01,color=".89",zorder=0)
            ax.axhline(0,color=".4",lw=.55)
            if i==0:
                ax.tick_params(labelbottom=False)
            if j>0:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(f"Test AUC difference\n$d={d}$")
                if i==0: panel(ax,"(b)",x=-.41,y=1.09)
            if j==3:
                # Anchor labels outside the axes and separate their baselines in points.
                ordered = sorted(ends,key=lambda r:r[2])
                height = ax.get_position().height * fig.get_figheight() * 72
                gap = 11 * (limits[1] - limits[0]) / height
                locations = [r[2] for r in ordered]
                for k in range(1, len(locations)):
                    locations[k] = max(locations[k], locations[k-1] + gap)
                shift = (locations[0] + locations[-1] - ordered[0][2] - ordered[-1][2]) / 2
                for (name,x,y,c), p in zip(ordered, locations):
                    ax.annotate(name,(x,y),xytext=(1.08,p-shift),textcoords=ax.get_yaxis_transform(),
                                fontsize=7.2,ha="left",va="center",color=c,annotation_clip=False,
                                arrowprops={"arrowstyle":"-","color":c,"lw":.55})
    columns(axs)
    fig.text(.48,.093,"Training samples $N$",ha="center")
    key(fig,{m:style(m) for m in per_n},ncol=3,y=.026)
    handles=[Line2D([],[],color=style(m)[0],marker=style(m)[1],ls="none") for m in main_models]
    fig.legend(handles,main_models,loc="center",
               bbox_to_anchor=(.49,.608),ncol=4,frameon=False,fontsize=7.5)
    save(fid,fig,"quantum_vs_best_classical.pdf")


def a3():
    fid="A3"
    models=["QKRR-ZZ","QKRR-Angle","VQC-L1"]
    fig,axes=plt.subplots(1,2,figsize=(FULL,2.55),gridspec_kw={"width_ratios":[3,1.1]})
    fig.subplots_adjust(left=.11,right=.98,bottom=.29,top=.85,wspace=.32)
    classical_forest(fid,axes,models)
    key(fig,{m:style(m) for m in models},ncol=3,y=.035)
    save(fid,fig,"appendix_classical_contrasts.pdf")


def figure4():
    fid="4"
    df=table(fid,"fig6_aulc_vs_shots")
    fig,axes=plt.subplots(2,4,figsize=(FULL,4.05),sharex=True,sharey=True)
    fig.subplots_adjust(left=.11,right=.985,bottom=.20,top=.895,wspace=.16,hspace=.22)
    columns(axes)
    for i,d in enumerate([4,8]):
        for j,ds in enumerate(DS):
            ax=axes[i,j]
            for m in KERNELS:
                s=df.query("dataset==@ds and d==@d and model==@m").sort_values("shots")
                curve(fid,ax,s,m,"shots","loss_median",("loss_ci95_lo","loss_ci95_hi"))
            ax.set_xscale("log"); ax.set_xticks([100,1000,10000],["100","1,000","10,000"])
            ax.xaxis.set_minor_locator(NullLocator()); ax.set_ylim(shared_range(df,"loss_ci95_lo","loss_ci95_hi"))
            ax.axhline(0,color=".4",lw=.55); ax.axhline(.01,color=".4",lw=.65,ls=":")
            if j==0: ax.set_ylabel(f"AULC loss\n$d={d}$"); panel(ax,["(a)","(b)"][i],x=-.39,y=1.06)
    fig.text(.55,.115,"Shots per kernel entry",ha="center")
    key(fig,{m:style(m) for m in KERNELS},ncol=4)
    save(fid,fig,"finite_shots.pdf")


def figure5():
    fid="5"
    df=table(fid,"fig4_dense_bandwidth_curves")
    r4=table(fid,"R4_vs_other_grids")
    fig,axes=plt.subplots(2,4,figsize=(FULL,4.16),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.985,bottom=.20,top=.895,wspace=.15,hspace=.22)
    columns(axes)
    cv,sep=5.3,3.0
    for i,d in enumerate([4,8]):
        for j,ds in enumerate(DS):
            ax=axes[i,j]
            for fam,m in [("zz","QKRR-ZZ"),("angle","QKRR-Angle")]:
                s=df.query("dataset==@ds and d==@d and family==@fam").sort_values("bandwidth")
                curve(fid,ax,s,m,"bandwidth","aulc_median",("aulc_q1","aulc_q3"))
                s=r4.query("dataset==@ds and d==@d and model==@m")
                color,mk,_=style(m)
                offset = .86 if fam == "zz" else 1
                ax.plot(cv*offset,s.aulc_R4_width_matched,marker=mk,color=color,mec=".22",mew=.55,ls="none")
            rb=df.query("dataset==@ds and d==@d and family=='rbf'").nlargest(1,"aulc_median")
            ax.axhline(rb.aulc_median.iloc[0],color=style("RBF-KRR")[0],ls="--",lw=1)
            rbf = r4.query("dataset==@ds and d==@d and model=='RBF-KRR'")
            ax.plot(cv*1.16, rbf.aulc_R4_width_matched, marker="D", color="white", mec=".22", mew=.55, ls="none")
            ax.axvline(sep,color=".48",ls=":",lw=.55)
            ax.set_xscale("log",base=2); ax.set_xlim(.011,7.7)
            ax.set_xticks([1/64,1/8,1,cv],["1/64","1/8","1","CV"]); ax.xaxis.set_minor_locator(NullLocator())
            ax.set_ylim(min(.45,df.aulc_q1.min()-.01),1.02)
            if j==0: ax.set_ylabel(f"AULC\n$d={d}$"); panel(ax,["(a)","(b)"][i],x=-.37,y=1.06)
    fig.text(.55,.128,"Bandwidth $\\gamma$",ha="center")
    fig.text(.55,.093,"Dashed: test-selected RBF bandwidth. Diamond: CV-selected RBF-KRR",
             ha="center", fontsize=6.5)
    key(fig,{m:style(m) for m in ["QKRR-ZZ","QKRR-Angle","RBF-KRR"]},ncol=3)
    save(fid,fig,"bandwidth.pdf")


def figure6():
    fid="6"
    k=table(fid,"fig5_kernel_concentration")
    g=table(fid,"fig5_vqc_gradients")
    fig=plt.figure(figsize=(FULL,5.2))
    gs=fig.add_gridspec(2,2,left=.12,right=.96,bottom=.14,top=.90,hspace=.56,wspace=.30)
    bandwidths={}
    for j,e in enumerate(["zz","angle"]):
        ax=fig.add_subplot(gs[0,j]); s=k.query("embedding==@e and dataset=='hidden_manifold'")
        for ix,(gamma,t) in enumerate(s.groupby("gamma")):
            label=f"$\\gamma={gamma:g}$"; bandwidths[label]=SCALE[ix]
            curve(fid,ax,t.sort_values("d"),label,"d","offdiag_var",custom=SCALE[ix])
        panel(ax,["(a) ZZ","(b) Angle"][j])
        scientific_y(ax); ax.set_xlabel("Qubits $d$")
        if j==0: ax.set_ylabel("Off-diagonal Gram variance")
        else: ax.legend(loc="best",fontsize=7.2,frameon=False)
    ax=fig.add_subplot(gs[1,:])
    for (l,gamma),s in g.groupby(["L","gamma"]):
        m=f"VQC-L{l}"; c,mk,ls=style(m)
        label=f"{m}, $\\gamma={gamma:g}$"
        curve(fid,ax,s.sort_values("d"),label,"d","grad_var_mean",
              custom=(c,mk,ls if gamma==.25 else "--"))
    panel(ax,"(c)"); scientific_y(ax); ax.set_xlabel("Qubits $d$")
    ax.set_ylabel("Gradient variance"); ax.legend(ncol=2,loc="best",fontsize=7.2,frameon=False)
    save(fid,fig,"scaling_with_qubits.pdf")


def h1():
    fid="H1"
    g=table(fid,"appendix_geometric_difference")
    fig,axes=plt.subplots(2,1,figsize=(FULL,4.9),sharex=True,sharey=True)
    fig.subplots_adjust(left=.115,right=.96,bottom=.20,top=.9,hspace=.37)
    keys={}
    for i,e in enumerate(["zz","angle"]):
        ax=axes[i]; s=g[g.embedding.eq(e)]
        for j,(gam,t) in enumerate(s.groupby("gamma")):
            vals=t.groupby("lambda").g_CQ.agg(["median","min","max"]).reset_index()
            label=f"$\\gamma={gam:g}$"; keys[label]=SCALE[j]
            color, _, _ = SCALE[j]
            ax.fill_between(vals["lambda"],vals["min"],vals["max"],color=color,alpha=.045,lw=0,zorder=1)
            for edge in ("min", "max"):
                ax.plot(vals["lambda"],vals[edge],color=color,lw=.42,alpha=.40,zorder=2)
            curve(fid,ax,vals,label,"lambda","median",custom=SCALE[j])
        ax.set_xscale("log"); scientific_y(ax); ax.set_ylabel("Geometric difference")
        ax.set_xticks([.0001,.001,.01,.1],["0.0001","0.001","0.01","0.1"])
        ax.xaxis.set_minor_locator(NullLocator())
        panel(ax,["(a) ZZ","(b) Angle"][i])
    axes[-1].set_xlabel("Regulariser $\\lambda$")
    key(fig,keys,ncol=4)
    save(fid,fig,"geometric_difference.pdf")



def table(fid, name):
    return pd.read_csv(TABLE/f"{name}.csv")


def configure_font(font_dir):
    if font_dir is None and shutil.which("kpsewhich"):
        query = subprocess.run(["kpsewhich", "lmroman10-regular.otf"], text=True, capture_output=True)
        if query.returncode == 0 and query.stdout.strip():
            font_dir = Path(query.stdout.strip()).parent
    if font_dir is not None:
        for font in sorted(font_dir.glob("lmroman10-*.otf")):
            font_manager.fontManager.addfont(font)
    font_manager.findfont("Latin Modern Roman", fallback_to_default=False)
    plt.style.use(HERE/"figures.mplstyle")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True, help="tables generated by the reproduction runner")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--font-dir", type=Path)
    args = parser.parse_args()
    global TABLE, OUT
    TABLE, OUT = args.tables.resolve(), args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    configure_font(args.font_dir)
    data = pd.concat([table("1", name) for name in ("percell_T1","percell_R2")])
    save("1", draw(data[data.model.isin(MODELS)]), "learning_curves_and_gaps.pdf")
    learning("1b",MODELS,"gap",["percell_T1","percell_R2"],"learning_curves_gaps_companion.pdf")
    figure2()
    figure3()
    figure4()
    figure5()
    figure6()
    learning("A1",KERNELS+["RBF-SVM","RBF-KRR"],"test_auc",["percell_T1"],"appendix_curves_kernels.pdf",limits=(.45,1.02))
    learning("A2",["VQC-L1","VQC-L4","VQC-ZZ-L4","VQC-L1-AllZ","MLP","GBDT","LogReg"],"test_auc",
             ["percell_T1","percell_R2","percell_R6"],"appendix_curves_other.pdf",limits=(.45,1.02))
    a3()
    h1()


if __name__ == "__main__":
    main()
