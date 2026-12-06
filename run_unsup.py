import time, json, pickle, numpy as np, pandas as pd
from common import *; from models import *
from sklearn.ensemble import IsolationForest; from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
R, S = pickle.load(open(f"{OUT}/data.pkl", "rb"))
wf, X, Q = R["wf"], R["X"], R["Q"]; tr = (wf.week < SPLIT_WEEK).values; te = ~tr; y = wf.y.values
sc = StandardScaler().fit(X[tr]); Xs = sc.transform(X)
qs = StandardScaler().fit(Q[tr].reshape(-1, Q.shape[2])); Qs = qs.transform(Q.reshape(-1, Q.shape[2])).reshape(Q.shape).astype(np.float32)
res = {}; scores = {}; times = {}
def evaluate(name, s_te, s_tr, thr_pct=95):
    thr = np.percentile(s_tr, thr_pct); flag = s_te >= thr
    k = int(y[te].sum()); order = np.argsort(-s_te); pk = y[te][order[:k]].mean()
    res[name] = dict(auc=roc_auc_score(y[te], s_te), ap=average_precision_score(y[te], s_te), p_at_k=float(pk),
        precision=float(y[te][flag].mean()) if flag.any() else 0.0, recall=float(flag[y[te] == 1].mean()), fpr=float(flag[y[te] == 0].mean()), flagged=float(flag.mean()))
    scores[name] = (s_tr, s_te)
t = time.time(); ifm = IsolationForest(n_estimators=200, contamination=0.05, max_features=1.0, random_state=SEED).fit(Xs[tr])
evaluate("Isolation Forest", -ifm.score_samples(Xs[te]), -ifm.score_samples(Xs[tr])); times["Isolation Forest"] = time.time() - t
t = time.time(); sub_i = np.random.default_rng(SEED).choice(np.where(tr)[0], min(6000, int(tr.sum())), replace=False); oc = OneClassSVM(nu=0.05, gamma="scale").fit(Xs[sub_i]); evaluate("One-Class SVM", -oc.score_samples(Xs[te]), -oc.score_samples(Xs[tr])); times["One-Class SVM"] = time.time() - t
for nm, build in [("LSTM Autoencoder", lstm_autoencoder), ("1D-CNN Autoencoder", cnn_autoencoder)]:
    seed_all(SEED); m = build(); t = time.time(); h = fit_ae(m, Qs[tr]); times[nm] = time.time() - t
    evaluate(nm, recon_error(m, Qs[te]), recon_error(m, Qs[tr]))
    res[nm]["epochs"] = len(h.history["loss"]); res[nm]["train_loss"] = [float(v) for v in h.history["loss"]]; res[nm]["val_loss"] = [float(v) for v in h.history["val_loss"]]
    if nm == "LSTM Autoencoder": m.save(f"{OUT}/lstm_ae.keras")
# detection by attacker subtype at the 95th-percentile threshold
sub = wf.subtype.values[te]
for nm in ["Isolation Forest", "LSTM Autoencoder", "One-Class SVM", "1D-CNN Autoencoder"]:
    thr = np.percentile(scores[nm][0], 95); fl = scores[nm][1] >= thr
    res[nm]["recall_classic"] = float(fl[(sub == "classic") & (y[te] == 1)].mean()); res[nm]["recall_evasive"] = float(fl[(sub == "evasive") & (y[te] == 1)].mean())
# contamination sensitivity of IF
sens = {}
for c in [0.01, 0.02, 0.05, 0.08, 0.10]:
    f = IsolationForest(n_estimators=200, contamination=c, random_state=SEED).fit(Xs[tr]); s_te = -f.score_samples(Xs[te]); thr = -f.offset_ * -1
    fl = f.predict(Xs[te]) == -1
    sens[c] = dict(auc=roc_auc_score(y[te], s_te), precision=float(y[te][fl].mean()) if fl.any() else 0, recall=float(fl[y[te] == 1].mean()), flagged=float(fl.mean()))
res["_if_contamination"] = sens; res["_times"] = times
res["_n"] = dict(train=int(tr.sum()), test=int(te.sum()), test_pos=int(y[te].sum()), train_pos=int(y[tr].sum()))
json.dump(res, open(f"{OUT}/unsup.json", "w"), indent=1); pickle.dump(scores, open(f"{OUT}/unsup_scores.pkl", "wb"))
for k, v in res.items():
    if not k.startswith("_"): print(k, {a: round(b, 3) for a, b in v.items() if isinstance(b, float)})
print(times); print(res["_if_contamination"])
