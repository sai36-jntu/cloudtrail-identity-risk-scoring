"""CloudTrail -> per-identity behavioural feature vectors (Groups A-E of the methodology)."""
import numpy as np, pandas as pd
from gen_data import SENSITIVE

FEATS = ["total_api_calls","unique_api_actions","unique_services_accessed","error_rate",
         "sensitive_api_count","sensitive_api_ratio","unique_sensitive_actions",
         "off_hours_ratio","temporal_entropy","weekend_ratio",
         "escalation_flag","service_transition_count","sts_assumerole_count"]
COUNT_FEATS = ["total_api_calls","unique_api_actions","unique_services_accessed","sensitive_api_count",
               "unique_sensitive_actions","service_transition_count","sts_assumerole_count"]
PATTERN = ["CreateRole", "AttachRolePolicy", "AssumeRole"]
ACCESS_DENIED = {"AccessDenied","AccessDeniedException","Client.UnauthorizedOperation","UnauthorizedOperation","AuthFailure"}


def prepare(ev, t0):
    ev = ev.sort_values(["id", "eventTime"]).reset_index(drop=True).copy()
    dt = (ev["eventTime"] - t0)
    ev["t"] = (dt.dt.total_seconds() // 60).astype(np.int64)          # minutes since start (UTC)
    ev["day"] = (ev["t"] // 1440).astype(int); ev["hour"] = ((ev["t"] % 1440) // 60).astype(int)
    ev["dow"] = ((ev["day"] + t0.dayofweek) % 7).astype(int)
    ev["is_sens"] = ev["eventName"].isin(SENSITIVE); ev["is_assume"] = ev["eventName"].eq("AssumeRole")
    ev["is_err"] = ev["errorCode"].isin(ACCESS_DENIED)
    ev["is_off"] = (ev["hour"] < 8) | (ev["hour"] >= 18); ev["is_wk"] = ev["dow"] >= 5
    prev_id = ev["id"].shift(); prev_t = ev["t"].shift(); prev_s = ev["eventSource"].shift()
    ev["trans"] = (prev_id == ev["id"]) & (ev["eventSource"] != prev_s) & ((ev["t"] - prev_t) <= 15)
    return ev


def chains(ev, window_min=60):
    """Escalation pattern CreateRole -> AttachRolePolicy -> AssumeRole completed inside one hour (Group D)."""
    sub = ev[ev["eventName"].isin(PATTERN)][["id", "t", "eventName"]]
    out = []
    for i, g in sub.groupby("id"):
        c = g.loc[g.eventName == PATTERN[0], "t"].values
        if len(c) == 0: continue
        a = g.loc[g.eventName == PATTERN[1], "t"].values; s = g.loc[g.eventName == PATTERN[2], "t"].values
        for tc in c:
            ta = a[(a >= tc) & (a <= tc + window_min)]
            if len(ta) == 0: continue
            ts = s[(s >= ta.min()) & (s <= tc + window_min)]
            if len(ts): out.append((i, int(ts.min())))
    if not out: return pd.DataFrame({"id": [], "t": [], "day": []})
    ch = pd.DataFrame(out, columns=["id", "t"]); ch["day"] = ch["t"] // 1440
    return ch


def window_features(ev, ch, win_col="win"):
    """Group events by (id, win) and compute the 13 features."""
    g = ev.groupby(["id", win_col])
    f = g.agg(total_api_calls=("t","size"), unique_api_actions=("eventName","nunique"),
              unique_services_accessed=("eventSource","nunique"), err=("is_err","sum"),
              sensitive_api_count=("is_sens","sum"), off=("is_off","sum"), wk=("is_wk","sum"),
              service_transition_count=("trans","sum"), sts_assumerole_count=("is_assume","sum"))
    f["error_rate"] = f["err"] / f["total_api_calls"]
    f["sensitive_api_ratio"] = f["sensitive_api_count"] / f["total_api_calls"]
    f["off_hours_ratio"] = f["off"] / f["total_api_calls"]; f["weekend_ratio"] = f["wk"] / f["total_api_calls"]
    us = ev[ev["is_sens"]].groupby(["id", win_col])["eventName"].nunique().rename("unique_sensitive_actions")
    f = f.join(us); f["unique_sensitive_actions"] = f["unique_sensitive_actions"].fillna(0)
    hc = ev.groupby(["id", win_col, "hour"]).size().rename("c").reset_index()
    hc["p"] = hc["c"] / hc.groupby(["id", win_col])["c"].transform("sum")
    hc["h"] = -hc["p"] * np.log2(hc["p"])
    f["temporal_entropy"] = hc.groupby(["id", win_col])["h"].sum()
    if len(ch):
        e = ch.groupby(["id", win_col]).size().rename("n_chain")
        f = f.join(e); f["escalation_flag"] = (f["n_chain"].fillna(0) > 0).astype(int)
    else:
        f["escalation_flag"] = 0
    return f[FEATS].reset_index()


def build_tables(ev, t0, W=7):
    ev = prepare(ev, t0); ch = chains(ev)
    ev["win"] = ev["day"] // W; ch["win"] = ch["day"] // W
    wf = window_features(ev, ch, "win")
    evd = ev.assign(dwin=ev["day"]); chd = ch.assign(dwin=ch["day"])
    df = window_features(evd, chd, "dwin").rename(columns={"dwin": "day"})
    return ev, ch, wf, df


def seq_tensor(daily, ids_wins, W=7):
    """(N, W, m) tensor of daily features for the (id, win) pairs; inactive days are all-zero rows."""
    arr = daily[FEATS].values.astype(np.float32)
    idx = {k: r for r, k in enumerate(zip(daily["id"].values, daily["day"].values))}
    X = np.zeros((len(ids_wins), W, len(FEATS)), dtype=np.float32)
    for k, (i, w) in enumerate(ids_wins):
        for j in range(W):
            r = idx.get((i, w * W + j))
            if r is not None: X[k, j] = arr[r]
    return X


def log_scale(X, feats=FEATS):
    """log1p on count features (works for 2-D flat and 3-D sequence arrays)."""
    X = np.array(X, dtype=np.float32, copy=True); ci = [feats.index(c) for c in COUNT_FEATS]
    X[..., ci] = np.log1p(X[..., ci]); return X
