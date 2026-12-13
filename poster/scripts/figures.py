"""Draw the poster figures at print size (inches = inches on the A0 sheet)."""
import json, pickle, sys
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from data import *

from pathlib import Path
for _otf in Path("/usr/share/texmf-dist/fonts/opentype/public/lm").glob("lmroman10-*.otf"):
    mpl.font_manager.fontManager.addfont(str(_otf))
OUT = HERE.parent / "figures"; OUT.mkdir(exist_ok=True)
INK, MUTED, GRID, BLUE = "#14171f", "#4b5263", "#dfe2ea", "#0028A5"
COL = {(5,1):"#2a78d6",(10,1):"#1baf7a",(15,1):"#eb6834",(10,2):"#4a3aa7",(10,4):"#e34948"}
mpl.rcParams.update({"font.family":["Latin Modern Roman","DejaVu Serif"],"font.size":25,"axes.titlesize":29,"axes.titleweight":"bold",
    "axes.titlelocation":"left","axes.titlepad":16,"axes.labelsize":25,"xtick.labelsize":23,"ytick.labelsize":23,
    "legend.fontsize":23,"text.color":INK,"axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED,
    "axes.edgecolor":"#9aa0ad","axes.linewidth":1.5,"axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":True,"grid.color":GRID,"grid.linewidth":1.5,"axes.axisbelow":True,"mathtext.default":"regular"})
X = "×"; M = "−"
lab = lambda c: f"{c[0]}{X}{c[1]}"
num = lambda v, d=1: f"{v:.{d}f}".replace("-", M)
D = {e: {c: load(e, c) for c in NAME} for e in ENVS}

def save(fig, name):
    fig.savefig(OUT/f"{name}.png", dpi=200, facecolor="white"); plt.close(fig); print(name, fig.get_size_inches())

def envs():
    fig, axs = plt.subplots(1, 4, figsize=(15.2, 4.15)); fig.subplots_adjust(0.004, 0.02, 0.996, 0.86, wspace=0.05)
    for a, t in zip(axs, ("Spread", "Reference", "Comm", "Tag")):
        a.set(xlim=(0,3), ylim=(0,3), xticks=[], yticks=[], aspect="equal"); a.grid(False); a.set_title(t, loc="center", pad=12)
        for s in a.spines.values(): s.set(visible=True, color="#c5cad6", linewidth=2)
        a.set_facecolor("#f6f7fb")
    def ag(a, x, y, c, r=.17, t=None):
        a.add_patch(Circle((x,y), r, fc=c, ec="white", lw=2.5, zorder=4))
        if t: a.text(x, y-.01, t, ha="center", va="center", color="white", fontsize=23, weight="bold", zorder=5)
    def lm(a, x, y, c="#2b2f3a", r=.1): a.add_patch(Circle((x,y), r, fc=c, ec="none", zorder=3))
    def ar(a, p, q, c, ls="-"): a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=c, lw=3.5, ls=ls, mutation_scale=26, shrinkA=14, shrinkB=9), zorder=2)
    b, g, r, o = "#2a78d6", "#1baf7a", "#e34948", "#c77700"
    a = axs[0]
    for p, q in (((.55,1.0),(.6,2.4)), ((1.55,1.75),(2.45,2.3)), ((2.35,1.1),(1.45,.5))): ar(a,p,q,b); ag(a,*p,b); lm(a,*q)
    a = axs[1]; lm(a,.6,2.45,g,.13); lm(a,2.4,2.4,b,.13); lm(a,1.5,.5,r,.13)
    ar(a,(.65,1.2),(.6,2.45),"#6b7180"); ar(a,(2.35,1.2),(2.4,2.4),"#6b7180"); ag(a,.65,1.2,"#3b4252",t="1"); ag(a,2.35,1.2,"#3b4252",t="2")
    a.annotate("", (2.12,1.2), (.88,1.2), arrowprops=dict(arrowstyle="<|-|>", color=o, lw=3.5, ls="--", mutation_scale=24)); a.text(1.5,1.33,"message",ha="center",fontsize=22,color=o)
    a = axs[2]; lm(a,2.4,2.4,g,.13); lm(a,.6,2.45,r,.13); lm(a,2.4,.55,b,.13)
    ar(a,(1.85,1.3),(2.4,2.4),"#6b7180"); ag(a,.55,1.3,"#3b4252",t="S"); ag(a,1.85,1.3,"#3b4252",t="L")
    a.annotate("", (1.62,1.3), (.78,1.3), arrowprops=dict(arrowstyle="-|>", color=o, lw=3.5, ls="--", mutation_scale=24)); a.text(1.2,1.43,"message",ha="center",fontsize=22,color=o)
    a = axs[3]; lm(a,1.15,1.35,"#b9bfcc",.3); lm(a,2.15,.8,"#b9bfcc",.3)
    for p in ((.45,2.45),(.45,.55),(2.6,1.7)): ar(a,p,(1.6,2.35),r); ag(a,*p,r,.19)
    ag(a,1.6,2.35,g,.13)
    save(fig, "envs")

def curve(ax, c, key, lw=4):
    d = D["spread"][c]; m = d["curves"]; ks = pd.DataFrame(m.T).rolling(5, min_periods=1).mean().values.T
    mu, ci = ks.mean(0), 2.262*ks.std(0, ddof=1)/10**.5; x = d["steps"]/1e6
    ax.fill_between(x, mu-ci, mu+ci, color=COL[c], alpha=.2, lw=0); ax.plot(x, mu, color=COL[c], lw=lw)
    p = np.array(PAPER[key[0]]["curves"][key[1]]); ax.plot(p[:,0]/1e6, p[:,1], color=COL[c], lw=3.2, ls=(0,(4,2.2)), alpha=.95)
    return mu[-1]

def repro():
    fig = plt.figure(figsize=(30.6, 6.7)); gs = fig.add_gridspec(1, 3, left=.043, right=.993, bottom=.145, top=.88, wspace=.2, width_ratios=(1,1,.98))
    specs = [("More epochs, 1 mini-batch", [((5,1),"5_epochs"),((10,1),"10_epochs"),((15,1),"15_epochs")], "fig6a_spread_epochs", "epochs", 0),
             ("More mini-batches, 10 epochs", [((10,1),"1_minibatch"),((10,2),"2_minibatches"),((10,4),"4_minibatches")], "fig6b_spread_mb", "mini-batches", 1)]
    for i, (t, cs, k, unit, j) in enumerate(specs):
        ax = fig.add_subplot(gs[i]); hs = []
        for c, pk in cs: curve(ax, c, (k, pk)); hs.append(Line2D([],[],color=COL[c],lw=6,label=f"{c[j]} {unit if c[j]>1 or j==0 else 'mini-batch'}"))
        ax.set_xticks(range(0,21,5)); ax.set(title="Spread: "+t[0].lower()+t[1:], xlim=(0,20), ylim=(-135,-109), xlabel="Environment steps (millions)", ylabel="Episode return (higher is better)" if i==0 else "")
        hs += [Line2D([],[],color=MUTED,lw=4,label="ours (10 seeds)"), Line2D([],[],color=MUTED,lw=3.2,ls=(0,(4,2.2)),label="paper")]
        ax.legend(handles=hs, loc="lower right", frameon=False, ncol=2, columnspacing=1.2, handlelength=1.9)
        ax.yaxis.set_major_formatter(lambda v, _: num(v,0))
    ax = fig.add_subplot(gs[2]); y = 0; ticks = []; P = {"spread":10,"reference":15,"comm":15}
    ax.axvspan(-.5,.5,color="#e8edfb",lw=0); ax.axvline(0,color=MUTED,lw=2)
    for e, nm in (("spread","Spread"),("reference","Reference"),("comm","Comm")):
        for c, key in [((5,1),("fig6a","epochs","5_epochs")),((10,1),("fig6a","epochs","10_epochs")),((15,1),("fig6a","epochs","15_epochs")),
                       ((P[e],2),("fig6b","mb","2_minibatches")),((P[e],4),("fig6b","mb","4_minibatches"))]:
            p = PAPER[f"{key[0]}_{e}_{key[1]}"]["summary"][key[2]]["last_10pct_mean"]; f = D[e][c]["final"]
            ax.errorbar(f.mean()-p, y, xerr=f.std(ddof=1), fmt="o", ms=15, color=BLUE, elinewidth=3.5, capsize=0); ticks.append((y, lab(c))); y += 1
        ax.text(1.42, y-3, nm, ha="right", va="center", weight="bold", fontsize=28); y += .7
    ax.set(title=f"All 15 paper results: ours minus paper", xlim=(-1.1,1.45), ylim=(y-.5,-.7), xlabel="Difference in final return (bars: SD of our 10 seeds)")
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks]); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0, labelsize=22)
    ax.xaxis.set_major_formatter(lambda v,_: num(v,1)); save(fig, "repro")

def grid():
    cm = LinearSegmentedColormap.from_list("b", ["#f3f6fd","#b9c9f3","#5f80d9","#0028A5","#001a6b"]); nrm = PowerNorm(.5, 0, 16)
    fig = plt.figure(figsize=(14.9, 5.5)); gs = fig.add_gridspec(1, 3, left=.065, right=.995, bottom=.155, top=.865, wspace=.1, width_ratios=(1.25,1,1))
    for i,(e,nm,d) in enumerate((("spread","Spread",1),("reference","Reference",1),("comm","Comm",1))):
        ax = fig.add_subplot(gs[i]); best = max(D[e][c]["final"].mean() for c in NAME)
        for r,ep in enumerate((5,10,15)):
            for k,mb in enumerate((1,2,4)):
                f = D[e][(ep,mb)]["final"]; v = nrm(best-f.mean()); ax.add_patch(Rectangle((k-.48,r-.48),.96,.96,fc=cm(v),ec="none"))
                w = "white" if v > .42 else INK
                ax.text(k, r-.06, num(f.mean(),1 if e=="spread" else 2), ha="center", va="center", color=w, weight="bold", fontsize=31 if e=="spread" else 26)
                ax.text(k, r+.25, f"± {f.std(ddof=1):.1f}" if e=="spread" else f"± {f.std(ddof=1):.2f}", ha="center", va="center", color=w, fontsize=21)
        ax.set(title=nm, xlim=(-.5,2.5), ylim=(2.5,-.5), xticks=range(3), yticks=range(3), xticklabels=(1,2,4), xlabel="Mini-batches"); ax.grid(False)
        ax.set_yticklabels((5,10,15) if i==0 else []); ax.tick_params(length=0)
        if i==0: ax.set_ylabel("Epochs")
        for s in ax.spines.values(): s.set_visible(False)
    save(fig, "grid")

def why():
    fig = plt.figure(figsize=(14.9, 5.5)); gs = fig.add_gridspec(1, 2, left=.105, right=.985, bottom=.175, top=.865, wspace=.3)
    ax = fig.add_subplot(gs[0]); S = D["spread"]
    for c in NAME: ax.scatter(S[c]["move"]*1e3, S[c]["final"], s=130, color=BLUE, alpha=.6, ec="white", lw=1)
    off = {(5,1):(0,-52,"center"),(15,4):(-34,-8,"right"),(10,4):(-26,-30,"right"),(5,4):(20,16,"left")}
    for c,(dx,dy,ha) in off.items(): ax.annotate(lab(c),(np.exp(np.log(S[c]["move"]*1e3).mean()),np.median(S[c]["final"])),(dx,dy),textcoords="offset points",ha=ha,fontsize=24,weight="bold")
    ax.set(xscale="log", title="Main sweep (90 runs)", xlabel="Policy movement (log scale)", ylabel="Final return on Spread", ylim=(-140,-109)); ax.set_xticks([.5,1,2,5,10,20],["0.5","1","2","5","10","20"]); ax.minorticks_off()
    ax.yaxis.set_major_formatter(lambda v,_: num(v,0))
    k = pd.read_csv(REPO/"on-policy/onpolicy/scripts/results/spread_kl/summary.csv"); ax = fig.add_subplot(gs[1])
    for i,c in enumerate(("A","5x2","C","15x2")):
        for mode,col,dx in (("log","#e34948",-.17),("stop",BLUE,.17)):
            v = k[(k.config==c)&(k["mode"]==mode)].final_return.values
            ax.scatter([i+dx]*3, v, s=110, color=col, alpha=.45, ec="none"); ax.plot([i+dx-.14,i+dx+.14],[v.mean()]*2,color=col,lw=7,solid_capstyle="round")
    ax.set(title="With and without a limit", ylim=(-140,-109), xlim=(-.5,3.5)); ax.set_xticks(range(4),[f"5{X}1",f"5{X}2",f"15{X}1",f"15{X}2"]); ax.set_xlabel(f"Epochs {X} mini-batches"); ax.grid(axis="x",visible=False)
    ax.yaxis.set_major_formatter(lambda v,_: num(v,0))
    ax.legend(handles=[Line2D([],[],color="#e34948",lw=7,label="no limit"),Line2D([],[],color=BLUE,lw=7,label="stop at KL > 0.0078")],loc="lower left",frameon=False,handlelength=1.2)
    save(fig, "why")

def bench():
    import glob
    B = REPO/"benchmarl_runs/MPE/simple_speaker_listener"
    def fin(p):
        o=[]
        for s in (1,2,3):
            g=glob.glob(str(B/p/f"seed{s}")+"/**/scalars/collection_reward_episode_reward_mean.csv",recursive=True) or glob.glob(str(B/p/f"seed{s}")+"/**/scalars/collection_agents_reward_episode_reward_mean.csv",recursive=True)
            v=pd.read_csv(g[0],header=None)[1].values*2; o.append(v[-(len(v)//10):].mean())
        return np.array(o)
    rows=[("MAPPO","benchmarl_rmappo_tanh/C_ep15_mb1"),("QMIX","compare_tanh_same/qmix_authors_fix"),("MADDPG","compare_tanh_same/maddpg_authors")]
    fig, ax = plt.subplots(figsize=(5.8, 4.8)); fig.subplots_adjust(.30,.19,.97,.86)
    ORANGE = "#eb6834"
    pap={"MAPPO":-12.4,"QMIX":-13.5,"MADDPG":-27.6}
    for i,(n,p) in enumerate(rows):
        v=fin(p); mu, sd = v.mean(), v.std(ddof=1)
        print(n,v.round(2),round(mu,2),round(sd,2))
        ax.axhline(i, color="#eceff5", lw=1.5, zorder=0)
        ax.plot([pap[n],mu],[i,i],color="#aeb6c4",lw=3.5,zorder=1)
        ax.scatter(pap[n],i,s=260,fc="white",ec=MUTED,lw=3.5,zorder=3)
        ax.errorbar(mu,i,xerr=sd,fmt="s",ms=14,color=ORANGE,elinewidth=3,capsize=5,capthick=2.5,zorder=4)
        # Direct numeric labels placed cleanly on opposite sides of each dumbbell
        if mu < pap[n]:
            ax.text(mu - sd - 0.9, i, num(mu,1), ha="right", va="center", fontsize=20, color=ORANGE, weight="bold")
            ax.text(pap[n] + 0.9, i, num(pap[n],1), ha="left", va="center", fontsize=20, color=MUTED)
        else:
            ax.text(pap[n] - 0.9, i, num(pap[n],1), ha="right", va="center", fontsize=20, color=MUTED)
            ax.text(mu + sd + 0.9, i, num(mu,1), ha="left", va="center", fontsize=20, color=ORANGE, weight="bold")
    ax.set(ylim=(2.5,-.55),xlim=(-34.8,-6.8),xlabel="Final return on Comm")
    ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(5))
    ax.set_yticks(range(3),[r[0] for r in rows]); ax.tick_params(axis="y",length=0,labelsize=25,labelcolor=INK); ax.grid(axis="y",visible=False)
    ax.xaxis.set_major_formatter(lambda v,_: num(v,0))
    ax.legend(handles=[
        Line2D([],[],marker="s",ls="",ms=14,color=ORANGE,label="BenchMARL"),
        Line2D([],[],marker="o",ls="",ms=14,mfc="white",mec=MUTED,mew=3.2,label="paper")],
        loc="lower center",bbox_to_anchor=(.48,1.02),ncol=2,frameon=False,handletextpad=.25,columnspacing=1.0,fontsize=22)
    save(fig,"bench")

def ablation():
    """MAPPO in BenchMARL at each setting, with and without value/advantage normalization (Comm, Tanh),
    against our runs of the authors' code (seeds 1-3, as for BenchMARL). Bars: sample SD over seeds. The paper's values have no spread
    over seeds, so they are left out. The Tanh runs at 15x2 and 15x4 are read from RUNS (branch meow-runs)."""
    import glob
    B = REPO/"benchmarl_runs/MPE/simple_speaker_listener"
    def fin(p):
        o=[]
        for s in (1,2,3):
            g=glob.glob(str(B/p/f"seed{s}")+"/**/scalars/collection_reward_episode_reward_mean.csv",recursive=True)
            if not g: continue  # seeds without training CSVs are left out (15x4: 2 seeds)
            v=pd.read_csv(g[0],header=None)[1].values*2; o.append(v[-(len(v)//10):].mean())
        return np.array(o)
    cfgs=[((5,1),"A_ep5_mb1"),((10,1),"B_ep10_mb1"),((15,1),"C_ep15_mb1"),((10,2),"D_ep10_mb2"),((10,4),"E_ep10_mb4"),((15,2),"ep15_mb2"),((15,4),"ep15_mb4")]
    idx=pd.read_csv(REPO/"reproduction_runs/runs_index.csv"); idx=idx[idx.status=="done"]
    fig, ax = plt.subplots(figsize=(7.5, 4.8)); fig.subplots_adjust(.16,.19,.99,.98)
    ORANGE, GREY = "#eb6834", "#7f7f7f"
    for i,(c,f) in enumerate(cfgs):
        o=idx[(idx.scenario=="comm")&(idx.ppo_epochs==c[0])&(idx.mini_batches==c[1])&idx.seed.isin((1,2,3))].final_return
        if not len(o):
            o=pd.Series([json.load(open(RUNS/"comm/tanh/ablation_epochs_x_minibatches"/f"comm_{c[0]}x{c[1]}_seed{s}"/"DONE.json"))["final_return"] for s in (1,2,3)])
        assert len(o)==3; print(lab(c),"authors' code Tanh",round(o.mean(),2),round(o.std(),2))
        ax.errorbar(i-.25,o.mean(),yerr=o.std(),fmt="D",ms=9,color=BLUE,mew=2,elinewidth=3,capsize=6,capthick=3,zorder=4)
        for dx,v,col,mk in ((0,"benchmarl_rmappo_tanh",ORANGE,"s"),(.25,"benchmarl_rmappo_tanh_nonorm",GREY,"^")):
            r=fin(f"{v}/{f}"); print(lab(c),v,r.round(2),r.mean().round(2),r.std(ddof=1).round(2))
            ax.errorbar(i+dx,r.mean(),yerr=r.std(ddof=1),fmt=mk,ms=9,color=col,elinewidth=3,capsize=6,capthick=3,zorder=3)
    ax.set_xticks(range(len(cfgs)),[lab(c) for c,_ in cfgs]); ax.tick_params(axis="x",length=0,labelsize=21); ax.grid(axis="x",visible=False)
    ax.set(ylim=(-23.5,-10.2),xlim=(-.55,6.55),ylabel="Final return"); ax.yaxis.set_major_formatter(lambda v,_: num(v,0))
    ax.set_xlabel(f"Epochs {X} mini-batches",labelpad=4)
    ax.legend(handles=[Line2D([],[],marker="D",ls="",ms=12,color=BLUE,label="authors\u2019 code"),
        Line2D([],[],marker="s",ls="",ms=13,color=ORANGE,label="BenchMARL"),
        Line2D([],[],marker="^",ls="",ms=14,color=GREY,label="no norm.")],
        loc="lower right",ncol=3,frameon=True,framealpha=1,edgecolor="none",borderpad=.2,handletextpad=.1,columnspacing=.6,fontsize=20)
    save(fig,"ablation")

def tag():
    d=pd.read_csv(REPO/"report/data/tagfixprey_sweep/baseline/baseline_stochastic.csv"); d=d[(d.pred_step>0)&(d.pred_step<=10.0e6+5e3)&(d.prey_cfg=="epymarl")]
    s=d.groupby(["pred_cfg","pred_seed"]).touches.mean(); fig, ax = plt.subplots(figsize=(9.6,3.9)); fig.subplots_adjust(.13,.24,.985,.95)
    for i,(c,n) in enumerate((("A",(5,1)),("B",(10,1)),("C",(15,1)),("D",(10,2)),("E",(10,4)))):
        v=s[c].values; print(c,v.round(2),v.mean().round(3)); ax.bar(i,v.mean(),.62,color="#9db4ee"); ax.scatter([i]*len(v),v,s=130,color=BLUE,zorder=3,ec="white",lw=1.5)
    ax.set_xticks(range(5),[f"5{X}1",f"10{X}1",f"15{X}1",f"10{X}2",f"10{X}4"]); ax.set(xlabel=f"Epochs {X} mini-batches",ylabel="Touches/episode",ylim=(0,1.6)); ax.grid(axis="x",visible=False); ax.tick_params(axis="x",length=0); save(fig,"tag")

for f in (envs, repro, grid, why, bench, ablation, tag):
    if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: f()
