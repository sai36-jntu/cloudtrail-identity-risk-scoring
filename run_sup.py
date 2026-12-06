import time, json, pickle, numpy as np, pandas as pd
from common import *; from models import *
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier; from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler; from sklearn.metrics import *
from xgboost import XGBClassifier; from imblearn.over_sampling import SMOTE
from scipy.stats import chi2
R, S = pickle.load(open(f"{OUT}/data.pkl", "rb"))
wf, X, Q = S["wf"], S["X"], S["Q"]; y = wf.y.values; ids = wf.id.values
idm = S["meta"][["id","y"]].set_index("id").y
tr_ids, rest = train_test_split(idm.index.values, test_size=0.30, stratify=idm.values, random_state=SEED)
ca_ids, te_ids = train_test_split(rest, test_size=0.5, stratify=idm.loc[rest].values, random_state=SEED)
mtr, mca, mte = [np.isin(ids, a) for a in (tr_ids, ca_ids, te_ids)]
sc = StandardScaler().fit(X[mtr]); Xs = sc.transform(X)
qs = StandardScaler().fit(Q[mtr].reshape(-1, 13)); Qs = qs.transform(Q.reshape(-1, 13)).reshape(Q.shape).astype(np.float32)
Qf = Qs.reshape(len(Qs), -1)
cwt = lambda yy: (len(yy) / (3 * np.bincount(yy, minlength=3)))[yy]
def mk(name):
    if name == "Logistic Regression": return LogisticRegression(max_iter=2000, class_weight="balanced")
    if name == "Random Forest": return RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=1, random_state=SEED)
    if name.startswith("XGBoost"): return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9, tree_method="hist", n_jobs=1, random_state=SEED, eval_metric="mlogloss")
def feats(name): return Qf if name == "XGBoost (daily sequence)" else Xs
def fit_predict(name, tri, tei):
    if name in ("1D-CNN", "Transformer"):
        seed_all(SEED); m = cnn_classifier() if name == "1D-CNN" else transformer_classifier(); fit_clf(m, Qs[tri], y[tri]); return m.predict(Qs[tei], verbose=0), m
    F = feats(name); m = mk(name)
    if name.startswith("XGBoost"): m.fit(F[tri], y[tri], sample_weight=cwt(y[tri]))
    else: m.fit(F[tri], y[tri])
    return m.predict_proba(F[tei]), m
def metrics(yt, P):
    yp = P.argmax(1); Y = np.eye(3)[yt]
    return dict(accuracy=accuracy_score(yt, yp), precision=precision_score(yt, yp, average="macro", zero_division=0), recall=recall_score(yt, yp, average="macro"),
        f1=f1_score(yt, yp, average="macro"), recall_high=recall_score(yt == 2, yp == 2), auc=roc_auc_score(Y, P, average="macro", multi_class="ovr") if False else roc_auc_score(yt, P, multi_class="ovr", average="macro"),
        ap_high=average_precision_score(yt == 2, P[:, 2]))
names = ["Logistic Regression", "Random Forest", "XGBoost", "XGBoost (daily sequence)", "1D-CNN", "Transformer"]
tri = np.where(mtr)[0]; skf = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
cv = {n: [] for n in names}; oof = {n: np.zeros((len(tri), 3)) for n in names}; t_cv = {}
for n in names:
    t = time.time()
    for f, (a, b) in enumerate(skf.split(tri, y[tri], ids[tri])):
        P, _ = fit_predict(n, tri[a], tri[b]); oof[n][b] = P; cv[n].append(metrics(y[tri[b]], P))
    t_cv[n] = time.time() - t; print(n, {k: round(np.mean([d[k] for d in cv[n]]), 3) for k in cv[n][0]}, round(t_cv[n]), "s", flush=True)
# SMOTE ablation (flat features, RF and XGBoost)
sm = {}
for n in ["Random Forest", "XGBoost"]:
    r = []
    for a, b in skf.split(tri, y[tri], ids[tri]):
        Xa, ya = SMOTE(random_state=SEED).fit_resample(Xs[tri[a]], y[tri[a]]); m = mk(n); m.fit(Xa, ya); r.append(metrics(y[tri[b]], m.predict_proba(Xs[tri[b]])))
    sm[n] = {k: [np.mean([d[k] for d in r]), np.std([d[k] for d in r])] for k in r[0]}
# final refit on S-train -> calibration and test predictions
final = {}; P_ca = {}; P_te = {}; models = {}
for n in names:
    tei = np.where(mca | mte)[0]; P, m = fit_predict(n, tri, tei)
    P_ca[n] = P[mca[tei]]; P_te[n] = P[mte[tei]]; models[n] = m
test = {n: metrics(y[mte], P_te[n]) for n in names}
# McNemar (pooled out-of-fold) XGBoost vs others, bootstrap CI of macro-F1 on S-test
def mcn(a, b, yt):
    ca, cb = a == yt, b == yt; n01 = int((ca & ~cb).sum()); n10 = int((~ca & cb).sum())
    st = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1); return dict(n01=n01, n10=n10, chi2=st, p=float(1 - chi2.cdf(st, 1)))
yt = y[tri]; mc = {n: mcn(oof["XGBoost"].argmax(1), oof[n].argmax(1), yt) for n in names if n != "XGBoost"}
rng = np.random.default_rng(SEED); yte = y[mte]; ci = {}
for n in names:
    yp = P_te[n].argmax(1); bs = []
    for _ in range(500):
        i = rng.integers(0, len(yte), len(yte)); bs.append(f1_score(yte[i], yp[i], average="macro"))
    ci[n] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
summ = {n: {k: [float(np.mean([d[k] for d in cv[n]])), float(np.std([d[k] for d in cv[n]]))] for k in cv[n][0]} for n in names}
conf = {n: confusion_matrix(yte, P_te[n].argmax(1)).tolist() for n in names}
json.dump(dict(cv=summ, test=test, mcnemar=mc, ci=ci, smote=sm, times=t_cv, confusion=conf, n=dict(train=int(mtr.sum()), calib=int(mca.sum()), test=int(mte.sum()),
    classes=np.bincount(y).tolist(), ids=[len(tr_ids), len(ca_ids), len(te_ids)])), open(f"{OUT}/sup.json", "w"), indent=1)
pickle.dump(dict(P_ca=P_ca, P_te=P_te, mtr=mtr, mca=mca, mte=mte, sc=sc, qs=qs, models={k: v for k, v in models.items() if k in ("Random Forest", "XGBoost", "Logistic Regression")}), open(f"{OUT}/sup.pkl", "wb"))
models["1D-CNN"].save(f"{OUT}/cnn.keras"); models["Transformer"].save(f"{OUT}/transformer.keras")
print("TEST", {n: round(test[n]["f1"], 3) for n in names}); print("McNemar", {k: round(v["p"], 4) for k, v in mc.items()})
