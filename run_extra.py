import json, pickle, time, numpy as np, pandas as pd, shap
from common import *; from fusion import *
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr
R, S = pickle.load(open(f"{OUT}/data.pkl", "rb")); sup = pickle.load(open(f"{OUT}/sup.pkl", "rb")); un = pickle.load(open(f"{OUT}/unsup_scores.pkl", "rb"))
O = pickle.load(open(f"{OUT}/fusion_obj.pkl", "rb")); F = json.load(open(f"{OUT}/fusion.json"))
wf = R["wf"]; teR, trR = O["teR"], O["trR"]; yR = wf.y.values; X = {}
ext = {}
# ---------- rule-based CSPM proxy (O7) ----------
meta = R["meta"].set_index("id"); ident = wf.id.map(meta["ident"]).fillna("")
nonassume = wf.sensitive_api_count - wf.sts_assumerole_count
ruleA = wf.escalation_flag.values == 1; ruleB = ((nonassume > 0) & (~ident.str.endswith(":root"))).values; ruleC = ((wf.error_rate >= .5) & (wf.total_api_calls >= 50)).values
flag = ruleA | ruleB | ruleC; t = teR; sub = wf.subtype.values
irs = O["scores"]["F3 SACF (proposed)"]; n_alert = int(flag[t].sum()); order = np.argsort(-irs[t]); top = np.zeros(t.sum(), bool); top[order[:n_alert]] = True
neg = irs[t][yR[t] == 0]; thr5 = np.sort(neg)[int(.95 * len(neg))]; irs5 = irs[t] > thr5
def rep(fl):
    y = yR[t]; s = sub[t]; return dict(alerts=int(fl.sum()), recall=float(fl[y == 1].mean()), recall_classic=float(fl[(y == 1) & (s == "classic")].mean()), recall_evasive=float(fl[(y == 1) & (s == "evasive")].mean()),
        fpr=float(fl[y == 0].mean()), precision=float(y[fl].mean()) if fl.any() else 0.0)
ext["rules"] = {"Rule A (escalation chain)": rep(ruleA[t]), "Rule B (sensitive IAM action, non-root)": rep(ruleB[t]), "Rule C (access-denied burst)": rep(ruleC[t]),
                "Static rule set (A or B or C)": rep(flag[t]), "IRS at equal alert volume": rep(top), "IRS at 5% FPR": rep(irs5)}
# ---------- ablation and weight sensitivity ----------
PR, w3, rR, comps = O["PR"], O["w3"], O["rR"], O["comps"]
pool = lambda w: (PR * w * rR).sum(1) / (w * rR).sum(1)
abl = {"All components": rate_metrics(yR[t], pool(w3)[t])}
for k, c in enumerate(comps):
    w = w3.copy(); w[k] = 0; abl["without " + c] = rate_metrics(yR[t], pool(w)[t])
abl["Equal weights"] = rate_metrics(yR[t], pool(np.ones(len(comps)) / len(comps))[t])
rng = np.random.default_rng(SEED); aucs = [roc_auc_score(yR[t], pool(rng.dirichlet(np.ones(len(comps))))[t]) for _ in range(300)]
ext["ablation"] = abl; ext["weight_sens"] = dict(mean=float(np.mean(aucs)), sd=float(np.std(aucs)), min=float(np.min(aucs)), max=float(np.max(aucs)), draws=[float(a) for a in aucs])
# ---------- actor-level ranking ----------
d = wf[t].assign(irs=irs[t], inj=wf.injected[t]).groupby("id").agg(irs=("irs", "max"), inj=("y", "max")); d = d.sort_values("irs", ascending=False)
ext["actor"] = dict(n_actors=len(d), n_attackers=int(d.inj.sum()), p_at_10=float(d.inj.values[:10].mean()), p_at_20=float(d.inj.values[:20].mean()), p_at_n=float(d.inj.values[:int(d.inj.sum())].mean()), auc=float(roc_auc_score(d.inj, d.irs)))
# top natural (non-injected) actor-windows
nat = wf.assign(irs=irs, ident=ident.values)[(~wf.injected) & teR].sort_values("irs", ascending=False).head(12)
ext["top_natural"] = nat[["ident", "week", "total_api_calls", "unique_api_actions", "error_rate", "sensitive_api_count", "off_hours_ratio", "temporal_entropy", "escalation_flag", "irs"]].to_dict("records")
pickle.dump(nat, open(f"{OUT}/top_natural.pkl", "wb"))
# ---------- explainability ----------
mtr, mca, mte = sup["mtr"], sup["mca"], sup["mte"]; ZS = O["scS"].transform(S["X"]); Zte = ZS[mte]; yte = S["wf"].y.values[mte]
xg = O["xg_raw"]; rf = O["rf_raw"]
sv = shap.TreeExplainer(xg).shap_values(Zte[:1200]); sv = np.array(sv)
sv_high = sv[:, :, 2] if sv.ndim == 3 and sv.shape[2] == 3 else sv[2]
ms = np.abs(sv_high).mean(0); gain = xg.get_booster().get_score(importance_type="gain"); g = np.array([gain.get(f"f{i}", 0) for i in range(13)])
pi = permutation_importance(rf, Zte[:1200], yte[:1200], n_repeats=5, random_state=SEED, n_jobs=1).importances_mean
imp = pd.DataFrame(dict(feature=FEATS, shap=ms, xgb_gain=g, rf_perm=pi)).sort_values("shap", ascending=False)
ext["importance"] = imp.to_dict("records"); ext["rank_corr"] = dict(shap_gain=float(spearmanr(imp.shap, imp.xgb_gain)[0]), shap_perm=float(spearmanr(imp.shap, imp.rf_perm)[0]), gain_perm=float(spearmanr(imp.xgb_gain, imp.rf_perm)[0]))
pickle.dump(dict(sv=sv_high, Z=Zte[:1200], imp=imp), open(f"{OUT}/shap_S.pkl", "wb"))
# local explanation for the top-ranked injected window in R-test
xa = O["xg_al"]; i_top = np.where(teR)[0][np.argmax(irs[teR])]
sl = np.array(shap.TreeExplainer(xa).shap_values(O["ZR"][i_top:i_top + 1])); sl = sl[0, :, 2] if sl.ndim == 3 else sl[2][0]
pickle.dump(dict(i=i_top, sl=sl, row=wf.iloc[i_top]), open(f"{OUT}/shap_local.pkl", "wb"))
# ---------- shift-intensity sweep ----------
sweep = []
for lam in [0.0, 0.25, 0.5, 0.75, 1.0]:
    t0 = time.time(); Sl = build_S(lam=lam, n_id=1500, seed=11); Sl["X"] = log_scale(Sl["wf"][FEATS].values)
    idm = Sl["meta"][["id", "y"]].set_index("id").y
    a, b = train_test_split(idm.index.values, test_size=.3, stratify=idm.values, random_state=SEED); c, _ = train_test_split(b, test_size=.5, stratify=idm.loc[b].values, random_state=SEED)
    ids = Sl["wf"].id.values; spl = (np.isin(ids, a), np.isin(ids, c), np.isin(ids, np.setdiff1d(b, c)))
    o = run_fusion(R, Sl, spl, {"IF": un["Isolation Forest"], "AE": un["LSTM Autoencoder"]}, ae_S=None)
    sweep.append(dict(lam=lam, adv_raw=o["adv"]["raw"], adv_coral=o["adv"]["coral"], naive_xgb_auc=o["transfer"]["xg_raw"]["auc"], naive_xgb_ap=o["transfer"]["xg_raw"]["ap"],
        aligned_xgb_auc=o["transfer"]["xg_al"]["auc"], aligned_xgb_ap=o["transfer"]["xg_al"]["ap"], F0_auc=o["fusion"]["F0 naive weighted sum"]["auc"], F0_ap=o["fusion"]["F0 naive weighted sum"]["ap"],
        F2_auc=o["fusion"]["F2 rank + CORAL-aligned"]["auc"], F2_ap=o["fusion"]["F2 rank + CORAL-aligned"]["ap"], F3_auc=o["fusion"]["F3 SACF (proposed)"]["auc"], F3_ap=o["fusion"]["F3 SACF (proposed)"]["ap"],
        gate=o["rel_mean_R"], IF_auc=o["singles"]["Isolation Forest"]["auc"], IF_ap=o["singles"]["Isolation Forest"]["ap"]))
    print("sweep", lam, {k: round(v, 3) for k, v in sweep[-1].items()}, round(time.time() - t0), "s", flush=True)
ext["sweep"] = sweep
json.dump(ext, open(f"{OUT}/extra.json", "w"), indent=1, default=float)
print(json.dumps({k: ext[k] for k in ("rules", "actor", "rank_corr")}, indent=1, default=float)[:2500]); print({k: round(v["auc"], 3) for k, v in abl.items()})
