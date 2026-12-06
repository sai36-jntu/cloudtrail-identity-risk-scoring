import json, pickle, time, numpy as np
from common import *; from models import *; from fusion import *
from sklearn.preprocessing import StandardScaler
R, S = pickle.load(open(f"{OUT}/data.pkl", "rb")); sup = pickle.load(open(f"{OUT}/sup.pkl", "rb")); un = pickle.load(open(f"{OUT}/unsup_scores.pkl", "rb"))
spl = (sup["mtr"], sup["mca"], sup["mte"]); mtr, mca = spl[0], spl[1]
# S-native LSTM-AE for the weight-learning (labelled) side of the pipeline
qs = StandardScaler().fit(S["Q"][mtr].reshape(-1, 13)); Qs = qs.transform(S["Q"].reshape(-1, 13)).reshape(S["Q"].shape).astype(np.float32)
seed_all(SEED); ae = lstm_autoencoder(); fit_ae(ae, Qs[mtr]); aeS = recon_error(ae, Qs)
uns = {"IF": un["Isolation Forest"], "AE": un["LSTM Autoencoder"]}
t = time.time(); out = run_fusion(R, S, spl, uns, ae_S=aeS); print("fusion", round(time.time() - t), "s")
# shift diagnostics
Xr, Xs = R["X"][(R["wf"].week < SPLIT_WEEK).values], S["X"][mtr]
out["psi_ks"] = dict(zip(FEATS, psi_ks(Xr, Xs)))
for k, v in out["transfer"].items(): print("transfer", k, {a: round(b, 3) for a, b in v.items()})
print("adv", out["adv"], "rel", out["rel_mean_R"], out["rel_mean_S"])
for k, v in out["fusion"].items(): print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a not in ("weights",)}, {a: round(b, 2) for a, b in v.get("weights", {}).items()})
for k, v in out["singles"].items(): print("single", k, {a: round(b, 3) for a, b in v.items()})
obj = out.pop("_obj"); json.dump(out, open(f"{OUT}/fusion.json", "w"), indent=1, default=float)
pickle.dump(obj, open(f"{OUT}/fusion_obj.pkl", "wb"))
