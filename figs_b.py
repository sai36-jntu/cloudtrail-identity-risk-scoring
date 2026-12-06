import pickle, json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns, shap
from sklearn.metrics import roc_curve, precision_recall_curve
from matplotlib.gridspec import GridSpec
from common import *
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight"})
C = dict(navy="#1F3A5F", teal="#2A8C82", red="#C8423B", amber="#E0A030", grey="#8A94A0", purple="#6B5B95")
def save(n): plt.savefig(f"{FIG}/{n}.png", dpi=200); plt.close()
R, S = pickle.load(open(f"{OUT}/data.pkl", "rb")); wf = R["wf"]; SPLIT_WEEK = R["split"]; teR = (wf.week >= SPLIT_WEEK).values; y = wf.y.values[teR]
un = json.load(open(f"{OUT}/unsup.json")); us = pickle.load(open(f"{OUT}/unsup_scores.pkl", "rb")); sup = json.load(open(f"{OUT}/sup.json"))
F = json.load(open(f"{OUT}/fusion.json")); X = json.load(open(f"{OUT}/extra.json")); O = pickle.load(open(f"{OUT}/fusion_obj.pkl", "rb"))
# 4.x training curves and RE distribution
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
for a, nm in zip(ax, ["LSTM Autoencoder", "1D-CNN Autoencoder"]):
    a.plot(un[nm]["train_loss"], color=C["navy"], label="Training"); a.plot(un[nm]["val_loss"], color=C["red"], label="Validation"); a.set_title(nm, fontsize=9); a.set_xlabel("Epoch"); a.set_ylabel("MSE loss"); a.legend(fontsize=7)
save("fig_ae_curves")
s_tr, s_te = us["LSTM Autoencoder"]; thr = np.percentile(s_tr, 95); fig, ax = plt.subplots(figsize=(6.5, 3.2)); b = np.linspace(np.log10(min(s_te.min(), s_tr.min()) + 1e-6), np.log10(s_te.max()), 40)
ax.hist(np.log10(s_te[y == 0] + 1e-6), b, alpha=.7, color=C["navy"], density=True, label="Background windows"); ax.hist(np.log10(s_te[y == 1] + 1e-6), b, alpha=.7, color=C["red"], density=True, label="Injected attack windows")
ax.axvline(np.log10(thr), color="k", ls="--", lw=1); ax.text(np.log10(thr), ax.get_ylim()[1] * .9, "  95th percentile\n  of training RE", fontsize=7); ax.set_xlabel("log10 reconstruction error (test windows)"); ax.set_ylabel("Density"); ax.legend(fontsize=7); save("fig_re_dist")
# 5.1 ROC & PR unsupervised
cols = {"Isolation Forest": C["navy"], "LSTM Autoencoder": C["red"], "1D-CNN Autoencoder": C["amber"], "One-Class SVM": C["grey"]}
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
for n, c in cols.items():
    s = us[n][1]; f, t, _ = roc_curve(y, s); ax[0].plot(f, t, color=c, label=f"{n} (AUC {un[n]['auc']:.3f})"); p, r, _ = precision_recall_curve(y, s); ax[1].plot(r, p, color=c, label=f"{n} (AP {un[n]['ap']:.3f})")
ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set_xlabel("False-positive rate"); ax[0].set_ylabel("True-positive rate"); ax[0].legend(fontsize=6.5, loc="lower right"); ax[0].set_title("(a) ROC curves")
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].legend(fontsize=6.5, loc="lower left"); ax[1].set_title("(b) Precision-recall curves"); save("fig_unsup_roc")
fig, ax = plt.subplots(figsize=(6.5, 3.2)); names = list(cols); xx = np.arange(len(names)); ax.bar(xx - .2, [un[n]["recall_classic"] for n in names], .4, color=C["navy"], label="Classic escalation attackers"); ax.bar(xx + .2, [un[n]["recall_evasive"] for n in names], .4, color=C["amber"], label="Evasive (slow-and-low) attackers")
ax.set_xticks(xx); ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8); ax.set_ylabel("Recall at 95th-percentile threshold"); ax.legend(fontsize=7); ax.set_ylim(0, 1.05); save("fig_unsup_subtype")
cs = un["_if_contamination"]; fig, ax = plt.subplots(figsize=(6, 3.1)); k = list(cs); ax.plot([float(i) for i in k], [cs[i]["precision"] for i in k], "o-", color=C["navy"], label="Precision"); ax.plot([float(i) for i in k], [cs[i]["recall"] for i in k], "s-", color=C["red"], label="Recall"); ax.set_xlabel("Contamination parameter"); ax.legend(fontsize=7); save("fig_if_contam")
# 5.4 supervised
names = list(sup["cv"]); fig, ax = plt.subplots(figsize=(8, 3.3)); m = [sup["cv"][n]["f1"][0] for n in names]; sd = [sup["cv"][n]["f1"][1] for n in names]
ax.bar(range(len(names)), m, yerr=sd, capsize=3, color=[C["grey"], C["teal"], C["navy"], C["purple"], C["amber"], C["red"]]); ax.set_ylim(0.9, 1.0); ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=7); ax.set_ylabel("Macro-F1 (5-fold grouped CV)"); save("fig_sup_cv")
fig, axs = plt.subplots(1, 4, figsize=(11, 2.9))
for a, n in zip(axs, ["Random Forest", "XGBoost", "1D-CNN", "Transformer"]):
    cm = np.array(sup["confusion"][n]); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a, xticklabels=["Low", "Med", "High"], yticklabels=["Low", "Med", "High"]); a.set_title(n, fontsize=8); a.set_xlabel("Predicted")
axs[0].set_ylabel("Actual"); save("fig_sup_conf")
# 5.6 naive transfer score distributions
SR = O["SR"]; fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
for a, k, t in [(ax[0], "xg_raw", "(a) XGBoost trained on S, applied as-is"), (ax[1], "xg_al", "(b) XGBoost trained on CORAL-aligned S")]:
    s = SR[k][teR]; a.hist(s[y == 0], 25, alpha=.7, color=C["navy"], density=True, label="Background"); a.hist(s[y == 1], 25, alpha=.7, color=C["red"], density=True, label="Injected attacks"); a.axvline(.5, color="k", ls="--", lw=1); a.set_xlabel("P(High risk)"); a.set_title(t, fontsize=8)
ax[0].legend(fontsize=7); ax[0].set_ylabel("Density"); save("fig_transfer")
# 5.7 shift
ps = pd.DataFrame(F["psi_ks"]).T; ps.columns = ["PSI", "KS"]; ps = ps.sort_values("PSI", ascending=True)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8)); ax[0].barh(ps.index, ps.PSI, color=[C["red"] if v > .25 else C["amber"] if v > .1 else C["teal"] for v in ps.PSI]); ax[0].axvline(.25, color="k", ls="--", lw=.8); ax[0].set_xlabel("Population stability index"); ax[0].tick_params(axis="y", labelsize=7)
ax[1].barh(ps.index, ps.KS, color=C["navy"]); ax[1].set_xlabel("Kolmogorov-Smirnov statistic"); ax[1].tick_params(axis="y", labelleft=False); save("fig_shift")
sw = pd.DataFrame(X["sweep"]); fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.3))
for k, lab, c, mk in [("F0", "F0 naive sum", C["red"], "o"), ("F2", "F2 rank+CORAL", C["amber"], "s"), ("F3", "F3 SACF", C["navy"], "^"), ("IF", "Isolation Forest alone", C["grey"], "d")]:
    ax[0].plot(sw.lam, sw[k + "_auc"], mk + "-", color=c, label=lab); ax[1].plot(sw.lam, sw[k + "_ap"], mk + "-", color=c, label=lab)
ax[0].set_xlabel("Synthetic-domain cleanliness (lambda)"); ax[0].set_ylabel("ROC-AUC on R-test"); ax[1].set_xlabel("Synthetic-domain cleanliness (lambda)"); ax[1].set_ylabel("PR-AUC on R-test"); ax[0].legend(fontsize=6.5); save("fig_sweep")
# 5.8 fusion ROC / PR
sc = O["scores"]; comb = {"F0 naive weighted sum": C["red"], "F2 rank + CORAL-aligned": C["amber"], "F3 SACF (proposed)": C["navy"]}
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
for n, c in comb.items():
    s = sc[n][teR]; f, t, _ = roc_curve(y, s); ax[0].plot(f, t, color=c, label=n); p, r, _ = precision_recall_curve(y, s); ax[1].plot(r, p, color=c, label=n)
s = O["singles"]["LSTM Autoencoder"][teR]; f, t, _ = roc_curve(y, s); ax[0].plot(f, t, "--", color=C["grey"], label="LSTM-AE alone"); p, r, _ = precision_recall_curve(y, s); ax[1].plot(r, p, "--", color=C["grey"], label="LSTM-AE alone")
ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set_xlabel("False-positive rate"); ax[0].set_ylabel("True-positive rate"); ax[0].legend(fontsize=6.5, loc="lower right"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].legend(fontsize=6.5, loc="lower left"); save("fig_fusion_roc")
fu = F["fusion"]; fig, ax = plt.subplots(figsize=(8, 3.3)); comps = F["comps"]; pn = ["F0 naive weighted sum", "F1 rank-normalised", "F2 rank + CORAL-aligned", "F3 SACF (proposed)"]; bot = np.zeros(len(pn)); pal = [C["navy"], C["red"], C["teal"], C["amber"], C["grey"]]
for j, c in enumerate(comps):
    v = np.array([fu[p]["weights"][c] for p in pn]); ax.bar(range(len(pn)), v, bottom=bot, color=pal[j], label=c); bot += v
ax.set_xticks(range(len(pn))); ax.set_xticklabels([p.replace(" ", "\n", 1) for p in pn], fontsize=7); ax.set_ylabel("Weight"); ax.legend(fontsize=6.5, bbox_to_anchor=(1.01, 1)); save("fig_weights")
ab = X["ablation"]; fig, ax = plt.subplots(figsize=(8, 3.3)); ks = list(ab); ax.barh(ks[::-1], [ab[k]["ap"] for k in ks][::-1], color=C["teal"]); ax.set_xlabel("PR-AUC on R-test"); ax.tick_params(axis="y", labelsize=7.5); ax.set_xlim(.5, 1); save("fig_ablation")
d = X["weight_sens"]["draws"]; fig, ax = plt.subplots(figsize=(6, 3)); ax.hist(d, 25, color=C["navy"]); ax.axvline(fu["F3 SACF (proposed)"]["auc"], color=C["red"], ls="--", label="Learned weights"); ax.set_xlabel("ROC-AUC on R-test (300 random Dirichlet weight vectors)"); ax.set_ylabel("Count"); ax.legend(fontsize=7); save("fig_weight_sens")
rl = X["rules"]; ks = ["Static rule set (A or B or C)", "IRS at equal alert volume", "IRS at 5% FPR"]; fig, ax = plt.subplots(figsize=(7.5, 3.2)); xx = np.arange(3)
ax.bar(xx - .27, [rl[k]["recall"] for k in ks], .27, color=C["navy"], label="All attackers"); ax.bar(xx, [rl[k]["recall_classic"] for k in ks], .27, color=C["teal"], label="Classic"); ax.bar(xx + .27, [rl[k]["recall_evasive"] for k in ks], .27, color=C["amber"], label="Evasive")
ax.set_xticks(xx); ax.set_xticklabels(["Static rules", "IRS (equal alert\nvolume)", "IRS (5% FPR)"], fontsize=8); ax.set_ylabel("Recall"); ax.legend(fontsize=7); ax.set_ylim(0, 1.05); save("fig_rules")
# SHAP
sh = pickle.load(open(f"{OUT}/shap_S.pkl", "rb")); from features import FEATS
plt.figure(figsize=(7, 4.4)); shap.summary_plot(sh["sv"], sh["Z"], feature_names=FEATS, show=False, plot_size=None); plt.xlabel("SHAP value (impact on P(High risk))"); save("fig_shap_global")
imp = sh["imp"].set_index("feature"); r = imp.rank(ascending=False); fig, ax = plt.subplots(figsize=(7.2, 3.6)); xx = np.arange(len(imp)); 
for i, (c, col) in enumerate(zip(["shap", "xgb_gain", "rf_perm"], [C["navy"], C["amber"], C["teal"]])): ax.bar(xx + (i - 1) * .27, imp[c] / imp[c].max(), .27, color=col, label={"shap": "Mean |SHAP| (XGBoost)", "xgb_gain": "Gain (XGBoost)", "rf_perm": "Permutation (RF)"}[c])
ax.set_xticks(xx); ax.set_xticklabels(imp.index, rotation=60, ha="right", fontsize=7); ax.set_ylabel("Importance (scaled to max = 1)"); ax.legend(fontsize=7); save("fig_importance")
loc = pickle.load(open(f"{OUT}/shap_local.pkl", "rb")); o = np.argsort(np.abs(loc["sl"]))[::-1][:8][::-1]; fig, ax = plt.subplots(figsize=(6.5, 3.2)); ax.barh([FEATS[i] for i in o], loc["sl"][o], color=[C["red"] if v > 0 else C["teal"] for v in loc["sl"][o]]); ax.axvline(0, color="k", lw=.8); ax.set_xlabel("SHAP contribution to P(High risk), top-ranked test window"); save("fig_shap_local")
# Dashboard
irs = sc["F3 SACF (proposed)"]; meta = R["meta"].set_index("id"); wfx = wf.assign(irs=irs, ident=wf.id.map(meta["ident"]))
short = lambda s: (s.split("::")[-1] if "::" in s else s).replace("arn:aws:", "")[-34:]
last = wfx[wfx.week >= SPLIT_WEEK].groupby("id").agg(irs=("irs", "max"), ident=("ident", "first")).sort_values("irs", ascending=False).head(10)
fig = plt.figure(figsize=(12, 7.2)); gs = GridSpec(3, 3, figure=fig, hspace=.75, wspace=.45)
a = fig.add_subplot(gs[0:2, 0]); a.barh([f"{short(i)} #{k}" for k, i in zip(last.index, last.ident)][::-1], last.irs.values[::-1], color=[C["red"] if v > .7 else C["amber"] if v > .4 else C["teal"] for v in last.irs.values[::-1]]); a.set_title("Identity risk leaderboard (max IRS, test period)", fontsize=8.5, loc="left"); a.tick_params(axis="y", labelsize=6); a.set_xlim(0, 1)
a = fig.add_subplot(gs[0:2, 1:]); 
for i, (k, c) in enumerate(zip(last.index[:5], [C["red"], C["navy"], C["amber"], C["teal"], C["purple"]])):
    d = wfx[wfx.id == k].sort_values("week"); a.plot(d.week, d.irs, "o-", ms=3, color=c, label=f"#{k}")
a.axvline(SPLIT_WEEK - .5, color="k", ls="--", lw=.8); a.set_xlabel("Week index"); a.set_ylabel("IRS"); a.set_title("Per-identity IRS trend (weekly windows)", fontsize=8.5, loc="left"); a.legend(fontsize=6, ncol=5)
a = fig.add_subplot(gs[2, 0]); o2 = np.argsort(np.abs(loc["sl"]))[::-1][:6][::-1]; a.barh([FEATS[i] for i in o2], loc["sl"][o2], color=[C["red"] if v > 0 else C["teal"] for v in loc["sl"][o2]]); a.set_title("Contributing factors (SHAP), top window", fontsize=8.5, loc="left"); a.tick_params(labelsize=6)
ev = R["ev"]; acts = ["ListRoles", "GetPolicy", "CreateRole", "AttachRolePolicy", "AssumeRole", "GetObject", "GetSecretValue", "CreateAccessKey", "ListBuckets", "DescribeInstances"]
hm = ev[ev.id.isin(last.index[:6]) & ev.eventName.isin(acts)].groupby(["id", "eventName"]).size().unstack(fill_value=0).reindex(index=last.index[:6], columns=acts, fill_value=0)
a = fig.add_subplot(gs[2, 1]); sns.heatmap(np.log1p(hm), cmap="magma_r", cbar=False, ax=a, yticklabels=[f"#{i}" for i in hm.index]); a.set_title("Sensitive-API heatmap (log counts)", fontsize=8.5, loc="left"); a.tick_params(labelsize=5.5)
a = fig.add_subplot(gs[2, 2]); a.axis("off"); al = wfx[(wfx.escalation_flag == 1) & (wfx.week >= SPLIT_WEEK)].sort_values("irs", ascending=False).head(5)
a.set_title("Escalation pattern alerts", fontsize=8.5, loc="left")
for i, (_, r_) in enumerate(al.iterrows()): a.text(0, .85 - i * .18, f"#{int(r_.id)}  wk {int(r_.week)}  IRS {r_.irs:.2f}\nCreateRole>AttachRolePolicy>AssumeRole", fontsize=6.3, va="top", color=C["red"])
fig.suptitle("Identity risk posture dashboard (static render of the dashboard panels from pipeline outputs)", fontsize=10, fontweight="bold", y=.98); save("fig_dashboard")
print("figs_b done")
