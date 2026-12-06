import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from features import FEATS
import json as _j
import os as _os
_HOME = _os.environ.get('THESIS_HOME', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
try: SPLIT = _j.load(open(_os.path.join(_HOME, 'out', 'split.json')))['split']
except Exception: SPLIT = 42
SEED = 42
def coral_fit(Zs, Zt, eps=1.0):
    def pw(C, p):
        w, V = np.linalg.eigh(C); return (V * np.clip(w, 1e-8, None) ** p) @ V.T
    Cs = np.cov(Zs, rowvar=False) + eps * np.eye(Zs.shape[1]); Ct = np.cov(Zt, rowvar=False) + eps * np.eye(Zt.shape[1])
    return pw(Cs, -0.5) @ pw(Ct, 0.5)
def adv_auc(A, B, n=1500, seed=SEED):
    rng = np.random.default_rng(seed); a = A[rng.choice(len(A), min(n, len(A)), replace=False)]; b = B[rng.choice(len(B), min(n, len(B)), replace=False)]
    X = np.vstack([a, b]); y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    p = cross_val_predict(RandomForestClassifier(100, min_samples_leaf=3, n_jobs=1, random_state=seed), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))
def psi_ks(ref, cur, bins=10):
    """PSI over ten quantile bins of the pooled sample (robust to zero-inflated features) and the two-sample KS statistic."""
    from scipy.stats import ks_2samp
    out = []; pool = np.vstack([ref, cur])
    for j in range(ref.shape[1]):
        q = np.unique(np.quantile(pool[:, j], np.linspace(0, 1, bins + 1)))
        ks = float(ks_2samp(ref[:, j], cur[:, j]).statistic)
        if len(q) < 3: out.append((float("nan"), ks)); continue
        q[0], q[-1] = -np.inf, np.inf
        a = np.histogram(ref[:, j], q)[0] / len(ref) + 1e-4; b = np.histogram(cur[:, j], q)[0] / len(cur) + 1e-4
        out.append((float(((b - a) * np.log(b / a)).sum()), ks))
    return out
def ecdf_fn(ref):
    s = np.sort(ref); return lambda v: np.searchsorted(s, v, side="right") / len(s)
def minmax_fn(ref):
    lo, hi = ref.min(), ref.max(); return lambda v: np.clip((v - lo) / (hi - lo + 1e-12), 0, 1)
def search_weights(C, y, n=3000, seed=SEED):
    rng = np.random.default_rng(seed); best, bw = -1, None
    for w in np.vstack([np.eye(C.shape[1]), np.full((1, C.shape[1]), 1 / C.shape[1]), rng.dirichlet(np.ones(C.shape[1]), n)]):
        a = roc_auc_score(y, C @ w)
        if a > best: best, bw = a, w
    return bw
def logloss_weights(P, y, tau=0.05):
    k = P.shape[1]; P = np.clip(P, 1e-4, 1 - 1e-4)
    def f(z):
        w = np.exp(z) / np.exp(z).sum(); p = np.clip(P @ w, 1e-4, 1 - 1e-4); H = -(w * np.log(w + 1e-12)).sum()
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean() - tau * H
    r = minimize(f, np.zeros(k), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-4, fatol=1e-6)); w = np.exp(r.x) / np.exp(r.x).sum(); return w
def isotonic_maps(Cr, y):
    return [IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(Cr[:, k], y) for k in range(Cr.shape[1])]
def gated_pool(P, r, w):
    num = (P * (w * r)).sum(1); den = (w * r).sum(1) if r.ndim == 2 else None
    return num / den
def rate_metrics(y, s, ids=None, n_boot=200, seed=SEED):
    out = dict(auc=roc_auc_score(y, s), ap=average_precision_score(y, s))
    k = int(y.sum()); out["p_at_k"] = float(y[np.argsort(-s)[:k]].mean())
    neg = np.sort(s[y == 0]); thr = neg[int(0.95 * len(neg))]; out["recall_fpr5"] = float((s[y == 1] > thr).mean())
    if ids is not None:
        rng = np.random.default_rng(seed); u = np.unique(ids); g = {i: np.where(ids == i)[0] for i in u}; a, p = [], []
        for _ in range(n_boot):
            ii = np.concatenate([g[i] for i in rng.choice(u, len(u))]); 
            if y[ii].min() == y[ii].max(): continue
            a.append(roc_auc_score(y[ii], s[ii])); p.append(average_precision_score(y[ii], s[ii]))
        out["auc_ci"] = [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]; out["ap_ci"] = [float(np.percentile(p, 2.5)), float(np.percentile(p, 97.5))]
    return out

def run_fusion(R, S, spl, uns, ae_S=None, ae_R=None, full=True):
    """R: dict with X (log feats), wf; S: dict with X, wf; spl: (mtr, mca, mte) masks for S; uns: R-native unsupervised scores
    {'IF':(tr,te),'AE':(tr,te)}; ae_S: (S_train_scores, S_calib_scores) of an S-native LSTM-AE (optional)."""
    mtr, mca, mte = spl; XR, XS = R["X"], S["X"]; yS = S["wf"].y.values; yH = (yS == 2).astype(int)
    trR = (R["wf"].week < SPLIT).values; teR = ~trR; yR = R["wf"].y.values
    scR = StandardScaler().fit(XR[trR]); scS = StandardScaler().fit(XS[mtr]); ZR = scR.transform(XR); ZS = scS.transform(XS)
    M = coral_fit(ZS[mtr], ZR[trR]); ZSa = ZS @ M
    out = dict(adv=dict(raw=adv_auc(ZS[mtr], ZR[trR]), coral=adv_auc(ZSa[mtr], ZR[trR])))
    cw = (len(yS[mtr]) / (3 * np.bincount(yS[mtr])))[yS[mtr]]
    def fit_models(Ztr):
        rf = RandomForestClassifier(200, class_weight="balanced", n_jobs=1, random_state=SEED).fit(Ztr, yS[mtr])
        xg = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=.9, colsample_bytree=.9, tree_method="hist", n_jobs=1, random_state=SEED).fit(Ztr, yS[mtr], sample_weight=cw)
        return rf, xg
    rf_raw, xg_raw = fit_models(ZS[mtr]); rf_al, xg_al = fit_models(ZSa[mtr])
    pr = lambda m, Z: m.predict_proba(Z)[:, 2]
    # supervised scores: raw S-models fed R features (naive), aligned S-models fed R features
    SR = dict(rf_raw=pr(rf_raw, ZR), xg_raw=pr(xg_raw, ZR), rf_al=pr(rf_al, ZR), xg_al=pr(xg_al, ZR))
    SSc = dict(rf_raw=pr(rf_raw, ZS), xg_raw=pr(xg_raw, ZS), rf_al=pr(rf_al, ZSa), xg_al=pr(xg_al, ZSa))
    # naive transfer diagnostics
    out["transfer"] = {}
    for k in SR:
        s = SR[k][teR]; out["transfer"][k] = dict(auc=float(roc_auc_score(yR[teR], s)), ap=float(average_precision_score(yR[teR], s)), pred_high_rate=float((s >= .5).mean()),
            fpr=float((s[yR[teR] == 0] >= .5).mean()), recall=float((s[yR[teR] == 1] >= .5).mean()), precision=float(yR[teR][s >= .5].mean()) if (s >= .5).any() else 0.0)
    # discriminator-based reliability for gating (on aligned space)
    rng_d = np.random.default_rng(SEED); ia = rng_d.choice(np.where(mtr)[0], min(1500, mtr.sum()), replace=False); ib = rng_d.choice(np.where(trR)[0], min(1500, trR.sum()), replace=False)
    Zd = np.vstack([ZSa[ia], ZR[ib]]); yd = np.r_[np.ones(len(ia)), np.zeros(len(ib))]
    disc = RandomForestClassifier(200, min_samples_leaf=5, n_jobs=1, random_state=SEED, class_weight="balanced").fit(Zd, yd)
    rel = lambda Z: np.clip(disc.predict_proba(Z)[:, 1] / 0.5, 0, 1)
    # unsupervised components
    ifS = IsolationForest(n_estimators=200, contamination=.05, random_state=SEED).fit(ZS[mtr]); u1S = -ifS.score_samples(ZS); 
    u1R_tr, u1R_te = uns["IF"]; U1R = np.zeros(len(XR)); U1R[trR] = u1R_tr; U1R[teR] = u1R_te
    ua = None
    if ae_S is not None: ua = np.zeros(len(XR)); ua[trR] = uns["AE"][0]; ua[teR] = uns["AE"][1]
    comps = ["Isolation Forest", "LSTM Autoencoder", "Random Forest", "XGBoost", "Escalation flag"] if ae_S is not None else ["Isolation Forest", "Random Forest", "XGBoost", "Escalation flag"]
    eS = S["wf"]["escalation_flag"].values.astype(float); eR = R["wf"]["escalation_flag"].values.astype(float)
    def build(domain, kind):
        """return component matrix for domain in {'S','R'} for pipeline kind in {'naive','rank','aligned'}"""
        if domain == "S":
            u = [u1S]; 
            if ae_S is not None: u.append(ae_S)
            s = [SSc["rf_raw"], SSc["xg_raw"]] if kind != "aligned" else [SSc["rf_al"], SSc["xg_al"]]; e = eS; ref = mtr
        else:
            u = [U1R]
            if ae_S is not None: u.append(ua)
            s = [SR["rf_raw"], SR["xg_raw"]] if kind != "aligned" else [SR["rf_al"], SR["xg_al"]]; e = eR; ref = trR
        cols = []
        for v in u + s:
            cols.append(v)
        return np.column_stack(cols + [e]), ref
    def normalise(kind):
        CS, refS = build("S", kind); CR, refR = build("R", kind); NS = np.zeros_like(CS); NR = np.zeros_like(CR)
        for k in range(CS.shape[1]):
            if k == CS.shape[1] - 1: NS[:, k], NR[:, k] = CS[:, k], CR[:, k]; continue
            if kind == "naive":
                f = minmax_fn(CS[refS, k]) if k < len(comps) - 3 else (lambda v: v); g = minmax_fn(CR[refR, k]) if k < len(comps) - 3 else (lambda v: v)
            else:
                f, g = ecdf_fn(CS[refS, k]), ecdf_fn(CR[refR, k])
            NS[:, k], NR[:, k] = f(CS[:, k]), g(CR[:, k])
        return NS, NR
    res = {}; scores = {}
    for name, kind in [("F0 naive weighted sum", "naive"), ("F1 rank-normalised", "rank"), ("F2 rank + CORAL-aligned", "aligned")]:
        NS, NR = normalise(kind); w = search_weights(NS[mca], yH[mca]); s = NR @ w
        res[name] = rate_metrics(yR[teR], s[teR], R["wf"].id.values[teR]); res[name]["weights"] = dict(zip(comps, map(float, w))); scores[name] = s
        res[name]["s_calib_auc"] = float(roc_auc_score(yH[mca], NS[mca] @ w))
    # F3: ranks (aligned) -> isotonic calibration -> gated pooling with log-loss weights
    NS, NR = normalise("aligned"); iso = isotonic_maps(NS[mca], yH[mca])
    PS = np.column_stack([0.999 * iso[k].predict(NS[:, k]) + 0.001 * NS[:, k] for k in range(NS.shape[1])]); PR = np.column_stack([0.999 * iso[k].predict(NR[:, k]) + 0.001 * NR[:, k] for k in range(NR.shape[1])])
    w3 = logloss_weights(PS[mca], yH[mca]); sup_idx = [i for i, c in enumerate(comps) if c in ("Random Forest", "XGBoost")]
    rS = np.ones_like(PS); rR = np.ones_like(PR); rR[:, sup_idx] = rel(ZR)[:, None]
    s3 = (PR * w3 * rR).sum(1) / (w3 * rR).sum(1); s3S = (PS * w3).sum(1) / w3.sum()
    res["F3 SACF (proposed)"] = rate_metrics(yR[teR], s3[teR], R["wf"].id.values[teR]); res["F3 SACF (proposed)"]["weights"] = dict(zip(comps, map(float, w3)))
    res["F3 SACF (proposed)"]["s_calib_auc"] = float(roc_auc_score(yH[mca], s3S[mca])); scores["F3 SACF (proposed)"] = s3
    # F3 without gating (isolates the effect of the reliability gate)
    s3ng = (PR * w3).sum(1) / w3.sum(); res["F3 without gating"] = rate_metrics(yR[teR], s3ng[teR], R["wf"].id.values[teR]); scores["F3 without gating"] = s3ng
    # single components on R-test
    singles = {"Isolation Forest": U1R, "Random Forest (naive)": SR["rf_raw"], "XGBoost (naive)": SR["xg_raw"], "Random Forest (aligned)": SR["rf_al"], "XGBoost (aligned)": SR["xg_al"], "Escalation flag": eR}
    if ae_S is not None: singles["LSTM Autoencoder"] = ua
    out["singles"] = {k: rate_metrics(yR[teR], v[teR]) for k, v in singles.items()}
    out["fusion"] = res; out["comps"] = comps; out["rel_mean_R"] = float(rel(ZR)[teR].mean()); out["rel_mean_S"] = float(rel(ZSa)[mca].mean())
    out["_obj"] = dict(scores=scores, PR=PR, PS=PS, NR=NR, w3=w3, rR=rR, comps=comps, iso=iso, disc=disc, M=M, scR=scR, scS=scS, rf_al=rf_al, xg_al=xg_al, rf_raw=rf_raw, xg_raw=xg_raw, sup_idx=sup_idx, teR=teR, trR=trR, SR=SR, singles=singles, ZR=ZR, ZSa=ZSa)
    return out
