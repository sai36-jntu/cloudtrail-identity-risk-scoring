import pickle, json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns, graphviz
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import *
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight"})
C = dict(navy="#1F3A5F", teal="#2A8C82", red="#C8423B", amber="#E0A030", grey="#8A94A0", light="#EAF0F6")
def save(n): plt.savefig(f"{FIG}/{n}.png", dpi=200); plt.close()
# ---------- graphviz diagrams ----------
def gv(name, build, rankdir="LR"):
    g = graphviz.Digraph(format="png", graph_attr=dict(rankdir=rankdir, dpi="200", fontname="Helvetica", nodesep="0.35", ranksep="0.45", pad="0.2"),
                         node_attr=dict(shape="box", style="rounded,filled", fontname="Helvetica", fontsize="11", margin="0.15,0.08", color="#1F3A5F"), edge_attr=dict(color="#555555", arrowsize="0.8"))
    build(g); g.render(f"{FIG}/{name}", cleanup=True)
def w31(g):
    g.node("a", "Phase 1\nData ingestion &\npre-processing\n(flaws.cloud CloudTrail,\nIEEE DataPort-schema set)", fillcolor="#DCE6F2")
    g.node("b", "Phase 2\nFeature engineering\n13 behavioural features\n(Groups A-E, 7-day window W)", fillcolor="#DCE6F2")
    g.node("c", "Phase 3\nUnsupervised detection\nIsolation Forest | LSTM-AE\n(+ OCSVM, CNN-AE baselines)", fillcolor="#D5EDE9")
    g.node("d", "Phase 4\nSupervised classification\nRF | XGBoost | 1D-CNN | Transformer\n(+ LR baseline)", fillcolor="#D5EDE9")
    g.node("e", "Phase 5\nShift diagnostics &\ncorrelation alignment (CORAL)", fillcolor="#FBE9C8")
    g.node("f", "Phase 6\nShift-aware calibrated fusion\n(Identity Risk Score, IRS)", fillcolor="#F7D9D6")
    g.node("h", "Phase 7\nEvaluation, SHAP explanations,\nrule-based CSPM comparison", fillcolor="#E5E5F2")
    g.node("i", "Posture-scoring\ndashboard", fillcolor="#F2F2F2")
    for a, b in [("a", "b"), ("b", "c"), ("b", "d"), ("d", "e"), ("c", "f"), ("e", "f"), ("f", "h"), ("h", "i")]: g.edge(a, b)
gv("fig_workflow", w31, rankdir="TB")
def f11(g):
    g.node("p", "Problem\nStatic CSPM = temporal & behaviour blind;\nsynthetic labels vs real-log shift", fillcolor="#F7D9D6")
    g.node("o", "Objectives O1-O7", fillcolor="#DCE6F2"); g.node("m", "Methods\nfeatures -> anomaly detection ->\nclassification -> calibrated fusion", fillcolor="#D5EDE9")
    g.node("e", "Evaluation\nreal logs + controlled attack injection;\nrule-based baseline; SHAP", fillcolor="#FBE9C8"); g.node("c", "Contribution\nIRS framework & evidence on\nwhen synthetic supervision helps", fillcolor="#E5E5F2")
    for a, b in [("p", "o"), ("o", "m"), ("m", "e"), ("e", "c")]: g.edge(a, b)
gv("fig_design", f11)
def f32(g):
    g.node("r", "Real flaws.cloud\nCloudTrail chunk\n(100,000 events)", fillcolor="#DCE6F2"); g.node("i", "Controlled attack\ninjection (40 actors,\nlabelled)", fillcolor="#F7D9D6")
    g.node("R", "Domain R\n(real background + injected)\nunlabelled in practice", fillcolor="#D5EDE9"); g.node("s", "Domain S\nCloudTrail-schema synthetic\nlabelled Low/Medium/High", fillcolor="#FBE9C8")
    g.node("u", "Unsupervised models\n(trained on R)", fillcolor="#EEEEEE"); g.node("l", "Supervised models\n(trained on S)", fillcolor="#EEEEEE"); g.node("f", "Fusion -> IRS\nevaluated on R-test", fillcolor="#E5E5F2")
    for a, b in [("r", "R"), ("i", "R"), ("R", "u"), ("s", "l"), ("u", "f"), ("l", "f")]: g.edge(a, b)
gv("fig_dataflow", f32)
def f36(g):
    g.node("x1", "Isolation Forest\nscore", fillcolor="#D5EDE9"); g.node("x2", "LSTM-AE\nreconstruction error", fillcolor="#D5EDE9"); g.node("x3", "RF P(High)\n(CORAL-aligned)", fillcolor="#FBE9C8"); g.node("x4", "XGBoost P(High)\n(CORAL-aligned)", fillcolor="#FBE9C8"); g.node("x5", "Escalation\nflag", fillcolor="#DCE6F2")
    g.node("n", "Step 1\nDomain-native rank\nnormalisation (ECDF)", fillcolor="#EEEEEE"); g.node("c", "Step 2\nIsotonic calibration\nrank -> P(High risk)\n(labelled calibration set)", fillcolor="#EEEEEE")
    g.node("r", "Step 3\nReliability gate r(x)\nfrom domain discriminator\n(supervised parts only)", fillcolor="#F7D9D6"); g.node("p", "Step 4\nGated linear opinion pool\nentropy-regularised weights", fillcolor="#EEEEEE"); g.node("o", "IRS in [0,1]", fillcolor="#E5E5F2")
    for x in ["x1", "x2", "x3", "x4", "x5"]: g.edge(x, "n")
    g.edge("n", "c"); g.edge("c", "p"); g.edge("r", "p"); g.edge("p", "o")
gv("fig_fusion", f36)
# ---------- neural architecture drawings ----------
def arch(name, blocks, title, colors):
    fig, ax = plt.subplots(figsize=(11, 2.3)); ax.axis("off"); n = len(blocks); w = 0.80 / n
    for i, (b, c) in enumerate(zip(blocks, colors)):
        x = 0.02 + i * (0.96 / n); ax.add_patch(FancyBboxPatch((x, 0.18), w, 0.6, boxstyle="round,pad=0.01,rounding_size=0.015", fc=c, ec=C["navy"], lw=1.1, transform=ax.transAxes))
        ax.text(x + w * 0.5, 0.48, b, ha="center", va="center", fontsize=6.6, transform=ax.transAxes)
        if i < n - 1: ax.add_patch(FancyArrowPatch((x + w + 0.002, 0.48), (x + 0.96 / n - 0.002, 0.48), arrowstyle="-|>", mutation_scale=9, color=C["navy"], transform=ax.transAxes))
    ax.text(0.5, 0.95, title, ha="center", fontsize=10, fontweight="bold", transform=ax.transAxes); save(name)
E, D, N = "#D5EDE9", "#FBE9C8", "#DCE6F2"
arch("fig_lstm_ae", ["Input\n(T=7, m=13)", "LSTM 64\n(sequence)", "LSTM 32\n(last state)", "Dense 16\nlatent z", "RepeatVector\n(T=7)", "LSTM 32\n(sequence)", "LSTM 64\n(sequence)", "Dense m=13\nper step\n(x-hat)"],
     "LSTM autoencoder: encoder (green), latent code, decoder (amber)", [N, E, E, "#F7D9D6", D, D, D, N])
arch("fig_cnn", ["Input\n(T=7, m=13)", "Conv1D 32\nk=3, ReLU", "Conv1D 64\nk=3, ReLU", "Global\nmax pooling", "Dense 64\nReLU", "Dropout 0.3", "Dense 3\nsoftmax"], "1D-CNN classifier (Low / Medium / High risk)", [N, E, E, D, D, D, N])
arch("fig_transformer", ["Input\n(T=7, m=13)", "Dense 32 +\nposition\nembedding", "Multi-head\nattention (4)\n+ Add&Norm", "Feed-forward\n64 -> 32\n+ Add&Norm", "x 2 encoder\nblocks", "Global average\npooling", "Dense 32 +\nDropout 0.3", "Dense 3\nsoftmax"], "Transformer-encoder classifier (Low / Medium / High risk)", [N, E, E, E, "#F7D9D6", D, D, N])
# ---------- real-data exploratory figures ----------
R, S = pickle.load(open(f"{OUT}/data.pkl", "rb")); st = R["stats"]; SP = R["split"]
mo = pd.Series(st["months"]); fig, ax = plt.subplots(1, 2, figsize=(10, 3.4)); ax[0].bar(range(len(mo)), mo.values, color=C["navy"]); ax[0].set_yscale("log"); ax[0].set_xticks(range(0, len(mo), 3)); ax[0].set_xticklabels(mo.index[::3], rotation=70, fontsize=7); ax[0].set_ylabel("Events (log scale)"); ax[0].set_title("(a) Events per month")
t = pd.Series(st["types"]); t = t[t > 1].sort_values(); ax[1].barh(t.index, t.values, color=C["teal"]); ax[1].set_xscale("log"); ax[1].set_xlabel("Events (log scale)"); ax[1].set_title("(b) Events by userIdentity type"); save("fig_real_monthly")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2)); a = np.array(st["actor_counts"])
ax[0].loglog(np.arange(1, len(a) + 1), a, color=C["navy"]); ax[0].set_xlabel("Actor rank"); ax[0].set_ylabel("Events"); ax[0].set_title("(a) Events per actor (principal + source IP)")
e = st["top_events"][:12]; ax[1].barh([k for k, v in e][::-1], [v for k, v in e][::-1], color=C["amber"]); ax[1].set_xscale("log"); ax[1].set_title("(b) Twelve most frequent API actions"); ax[1].set_xlabel("Events (log scale)"); save("fig_real_actors")
hh = pd.DataFrame(st["hd"])
fig, ax = plt.subplots(figsize=(8, 2.8)); sns.heatmap(np.log1p(hh), cmap="viridis", ax=ax, cbar_kws=dict(label="log(1 + events)")); ax.set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], rotation=0); ax.set_xlabel("Hour of day (UTC)"); ax.set_ylabel(""); save("fig_real_heat")
wf, Sw = R["wf"], S["wf"]; show = ["total_api_calls", "error_rate", "off_hours_ratio", "temporal_entropy", "unique_api_actions", "service_transition_count"]
fig, axs = plt.subplots(2, 3, figsize=(10, 5))
for a, f in zip(axs.ravel(), show):
    xr = np.log1p(wf[f]) if f in ("total_api_calls", "unique_api_actions", "service_transition_count") else wf[f]; xs = np.log1p(Sw[f]) if f in ("total_api_calls", "unique_api_actions", "service_transition_count") else Sw[f]
    bins = np.histogram_bin_edges(np.r_[xr, xs], 30); a.hist(xr, bins, alpha=.6, color=C["navy"], density=True, label="Domain R (real + injected)"); a.hist(xs, bins, alpha=.6, color=C["amber"], density=True, label="Domain S (synthetic)")
    a.set_title(("log " if f in ("total_api_calls", "unique_api_actions", "service_transition_count") else "") + f, fontsize=8)
axs[0, 0].legend(fontsize=6.5); plt.subplots_adjust(hspace=0.45, wspace=0.3); save("fig_feat_dist")
from features import FEATS
fig, ax = plt.subplots(figsize=(7, 5.6)); cm = wf[FEATS].corr(method="spearman"); sns.heatmap(cm, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, annot=True, fmt=".1f", annot_kws=dict(size=6), cbar_kws=dict(label="Spearman rho")); ax.tick_params(labelsize=7); save("fig_corr")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2)); wk = wf.groupby("week").agg(w=("id", "size"), p=("y", "sum")); ax[0].bar(wk.index, wk.w, color=C["grey"], label="All windows"); ax[0].bar(wk.index, wk.p, color=C["red"], label="Injected attack windows"); ax[0].axvline(SP - .5, color="k", ls="--", lw=1); ax[0].text(SP, ax[0].get_ylim()[1] * .9, " test period", fontsize=8); ax[0].set_xlabel("Week index"); ax[0].set_ylabel("Actor-windows"); ax[0].legend(fontsize=7); ax[0].set_title("(a) Domain R: windows and injected attacks")
c = Sw.y.value_counts().sort_index(); ax[1].bar(["Low", "Medium", "High"], c.values, color=[C["teal"], C["amber"], C["red"]]); ax[1].set_title("(b) Domain S: class distribution"); ax[1].set_ylabel("Actor-windows"); save("fig_labels")
print("figs_a done")
