import pickle, json, numpy as np, pandas as pd
from common import *
def load_N():
    R, S = pickle.load(open(f"{OUT}/data.pkl", "rb")); wf, Sw = R["wf"], S["wf"]
    L = lambda n: json.load(open(f"{OUT}/{n}.json", encoding="utf8"))
    N = dict(unsup=L("unsup"), sup=L("sup"), fusion=json.loads(open(f"{OUT}/fusion.json").read().replace("NaN", "null")), extra=L("extra"))
    st = R["stats"]; sp = R["split"]; tr = wf.week < sp
    N["psi"] = {k: (v[0] if v[0] is not None else float("nan"), v[1]) for k, v in N["fusion"]["psi_ks"].items()}
    te = wf[~tr]
    D = dict(real_events=st["events"], real_days=st["days"], n_actors=st["n_actors"], n_idents=st["n_idents"], n_ips=st["n_ips"], n_names=st["n_names"],
             all_events=R["n_all_ev"], inj_events=R["n_all_ev"] - R["n_real_ev"], R_windows=len(wf), R_pos=int(wf.y.sum()), R_pos_train=int(wf[tr].y.sum()), R_pos_test=int(te.y.sum()),
             n_train=int(tr.sum()), n_test=int((~tr).sum()), prev_train=100 * wf[tr].y.mean(), prev_test=100 * te.y.mean(), split=sp, n_weeks=R["n_weeks"], n_att=int(R["lab"].shape[0]),
             n_att_train=int((R["lab"].camp_start // 7 < sp).sum()), n_att_test=int((R["lab"].camp_start // 7 >= sp).sum()),
             test_classic=int(((te.subtype == "classic") & (te.y == 1)).sum()), test_evasive=int(((te.subtype == "evasive") & (te.y == 1)).sum()),
             n_classic=int((R["lab"].subtype == "classic").sum()), n_evasive=int((R["lab"].subtype == "evasive").sum()),
             S_events=S.get("n_events", 1688747), S_windows=len(Sw), S_low=int((Sw.y == 0).sum()), S_med=int((Sw.y == 1).sum()), S_high=int((Sw.y == 2).sum()),
             raw_windows=R["n_raw_windows"], n_genuine=int((~wf.injected).sum()), test_actors=int(te.id.nunique()))
    D["removed_pct"] = 100 * (1 - D["R_windows"] / D["raw_windows"])
    g = wf[~wf.injected]; a = wf[wf.y == 1]
    def iqr(s, d=2): q = s.quantile([.25, .5, .75]).values; return f"{q[1]:.{d}f} ({q[0]:.{d}f} to {q[2]:.{d}f})"
    show = [("total_api_calls", 0), ("unique_api_actions", 0), ("unique_services_accessed", 0), ("error_rate", 2), ("sensitive_api_count", 0), ("off_hours_ratio", 2), ("temporal_entropy", 2), ("service_transition_count", 0), ("escalation_flag", 2)]
    N["stats"] = [[f, iqr(g[f], d), iqr(a[f], d), iqr(Sw[f], d)] for f, d in show]
    med = lambda df, c: float(df[c].median())
    D.update(med_real=med(g, "total_api_calls"), med_S=med(Sw, "total_api_calls"), med_att=med(a, "total_api_calls"), act_real=med(g, "unique_api_actions"), act_att=med(a, "unique_api_actions"), act_S=med(Sw, "unique_api_actions"),
             off_real=med(g, "off_hours_ratio"), off_att=med(a, "off_hours_ratio"), off_S=med(Sw, "off_hours_ratio"), ent_real=med(g, "temporal_entropy"), ent_att=med(a, "temporal_entropy"), ent_S=med(Sw, "temporal_entropy"), err_att=med(a, "error_rate"), err_real=med(g, "error_rate"))
    ps = N["fusion"]["psi_ks"]
    N["psi_rows"] = [[k, "undefined (binary)" if v[0] is None or v[0] != v[0] else f"{v[0]:.2f}", f"{v[1]:.2f}"] for k, v in sorted(ps.items(), key=lambda kv: -(kv[1][1]))]
    D["psi_major"] = sum(1 for v in ps.values() if v[0] is not None and v[0] == v[0] and v[0] > .25); D["psi_defined"] = sum(1 for v in ps.values() if v[0] is not None and v[0] == v[0])
    from features import FEATS
    loc = pickle.load(open(f"{OUT}/shap_local.pkl", "rb")); o = np.argsort(-np.abs(loc["sl"]))[:4]
    N["local_top"] = [(FEATS[i], float(loc["sl"][i])) for i in o]; N["local_row"] = {k: float(loc["row"][k]) for k in ["total_api_calls", "unique_api_actions", "error_rate", "off_hours_ratio", "sensitive_api_count", "escalation_flag"]}
    N["local_is_inj"] = bool(loc["row"]["injected"]); N["local_ident"] = str(R["meta"].set_index("id").ident.get(int(loc["row"]["id"]), ""))
    N["data"] = D; N["real"] = st; return N
