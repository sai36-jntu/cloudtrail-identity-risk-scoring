"""Loader for real flaws.cloud CloudTrail chunks + controlled attack injection (labelled evaluation on real background)."""
import json, gzip, glob, os, numpy as np, pandas as pd
from gen_data import SVC

def _read_chunk(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f: recs = json.load(f)["Records"]
    n = len(recs); t = [None] * n; ty = [None] * n; ident = [None] * n; ip = [None] * n; en = [None] * n; es = [None] * n; ec = [None] * n
    for k, r in enumerate(recs):
        u = r.get("userIdentity") or {}; arn = u.get("arn"); typ = u.get("type", "Unknown")
        t[k] = r["eventTime"]; ty[k] = typ; ident[k] = arn if arn else f"{typ}:{u.get('principalId','NA')}"; ip[k] = r.get("sourceIPAddress", "NA")
        en[k] = r["eventName"]; es[k] = r["eventSource"]; ec[k] = r.get("errorCode") or ""
    del recs
    df = pd.DataFrame({"eventTime": pd.to_datetime(t, utc=True).tz_localize(None), "type": ty, "ident": ident, "ip": ip, "eventName": en, "eventSource": es, "errorCode": ec})
    for c in ["type", "ident", "ip", "eventName", "eventSource", "errorCode"]: df[c] = df[c].astype("category")
    return df

def _union(frames):
    from pandas.api.types import union_categoricals
    out = {"eventTime": pd.concat([f["eventTime"] for f in frames], ignore_index=True)}
    for c in ["type", "ident", "ip", "eventName", "eventSource", "errorCode"]:
        out[c] = pd.Series(union_categoricals([f[c] for f in frames]))
    return pd.DataFrame(out)

def load_cloudtrail(path):
    """path: a .json/.json.gz chunk, or a directory of chunks (all 20 flaws.cloud files)."""
    files = [path] if os.path.isfile(path) else sorted(f for f in glob.glob(os.path.join(path, "*")) if f.lower().endswith((".json", ".json.gz")))
    print(f"found {len(files)} CloudTrail file(s) in {path}", flush=True)
    if len(files) > 20: print("WARNING: more than 20 files found - check for duplicate downloads (the release has exactly 20 chunks)", flush=True)
    if not files: raise FileNotFoundError(f"no .json files found in {path}; put the 20 flaws.cloud files there or set FLAWS_PATH")
    frames = []
    for p in files:
        if os.path.isfile(p): frames.append(_read_chunk(p)); print("loaded", os.path.basename(p), len(frames[-1]), flush=True)
    df = _union(frames); del frames
    df["actor"] = (df["ident"].astype(str) + "|" + df["ip"].astype(str)).astype("category")
    df["id"] = df["actor"].cat.codes.astype(np.int64) + 1
    meta = df.groupby("id", observed=True).agg(actor=("actor", "first"), ident=("ident", "first"), ip=("ip", "first"), n=("eventName", "size")).reset_index()
    return df.drop(columns=["actor"]), meta

def inject_attackers(df, meta, t0, n_days, n_attackers=40, seed=3):
    """Add labelled synthetic attacker actors whose event vocabulary is drawn from the real log's own empirical distribution."""
    rng = np.random.default_rng(seed)
    cnt = df["eventName"].value_counts()
    src = dict(zip(df["eventName"].drop_duplicates().astype(str), df.drop_duplicates("eventName")["eventSource"].astype(str))); src.update(SVC)
    cnt.index = cnt.index.astype(str)
    recon = [n for n in cnt.index if n.startswith(("List","Describe","Get")) and src.get(n, "x.").split(".")[0] in ("iam","ec2","s3","sts","lambda","rds")]
    rw = np.minimum(cnt[recon].values, 400).astype(float); rw /= rw.sum()
    allp = (np.minimum(cnt.values, 400) / np.minimum(cnt.values, 400).sum())
    exfil = ["GetObject","ListObjects","GetSecretValue","GetBucketAcl"]; evas = ["CreateAccessKey","AttachUserPolicy","PutUserPolicy","CreatePolicy","SetDefaultPolicyVersion","UpdateUser"]
    off = np.array([0,1,2,3,4,5,20,21,22,23]); rows = []; lab = []
    nid0 = int(df["id"].max()); n_weeks = n_days // 7
    for k in range(n_attackers):
        aid = nid0 + 1 + k; sub = "classic" if rng.random() < 0.6 else "evasive"
        L = int(rng.integers(7, 22)); early = k < int(0.4 * n_attackers)
        c0 = int(rng.integers(28, int(0.64 * n_days))) if early else int(rng.integers(int(0.72 * n_days), n_days - L))
        ident = f"arn:aws:iam::811596193553:user/inj_{k:02d}"; ip = f"10.{k}.{int(rng.integers(0,255))}.{int(rng.integers(0,255))}"
        def add(day, names, hours, errp, mins=None):
            n = len(names)
            if n == 0: return
            m = rng.integers(0, 60, n) if mins is None else mins
            t = t0 + pd.to_timedelta(day*1440 + np.asarray(hours)*60 + m, unit="m") + pd.to_timedelta(rng.integers(0,60,n), unit="s")
            e = np.where(rng.random(n) < errp, "AccessDenied", "")
            rows.append(pd.DataFrame({"eventTime": t, "type":"IAMUser","ident":ident,"ip":ip,"eventName":names,
                                      "eventSource":[src.get(x,"iam.amazonaws.com") for x in names],"errorCode":e,"id":aid}))
        # benign-looking cover traffic, all weeks
        for d in range(max(0, c0 - 42), min(n_days, c0 + L + 42)):
            if rng.random() < 0.15:
                n = int(rng.integers(3, 15)); add(d, rng.choice(cnt.index.values, n, p=allp), rng.integers(8, 18, n), 0.04)
        for d in range(c0, c0 + L):
            if sub == "classic":
                if rng.random() < .8:
                    n = int(rng.integers(25, 80)); h = np.where(rng.random(n)<.6, rng.choice(off,n), rng.integers(8,18,n))
                    add(d, rng.choice(recon, n, p=rw), h, .28)
                if rng.random() < .55:
                    h = int(rng.choice(off)); m0 = int(rng.integers(0,20))
                    add(d, np.array(["CreateRole","AttachRolePolicy","AssumeRole"],dtype=object), np.full(3,h), 0.0,
                        mins=np.array([m0, m0+int(rng.integers(3,15)), m0+int(rng.integers(16,38))]))
                    nx = int(rng.integers(30,140)); add(d, rng.choice(exfil, nx, p=[.5,.2,.2,.1]), np.full(nx,(h+1)%24), .04)
            else:
                if rng.random() < .65:
                    n = int(rng.integers(8,25)); names = np.where(rng.random(n)<.35, rng.choice(evas,n), rng.choice(recon,n,p=rw))
                    h = np.where(rng.random(n)<.75, rng.integers(8,18,n), rng.integers(0,24,n)); add(d, names, h, .12)
                if rng.random() < .18:
                    n = int(rng.integers(1,3)); add(d, rng.choice(["AssumeRole","AttachRolePolicy"], n), rng.integers(8,18,n), 0.0)
                if rng.random() < .15:
                    nx = int(rng.integers(10,40)); add(d, rng.choice(exfil, nx), rng.integers(6,22,nx), .03)
        lab.append((aid, sub, c0, c0 + L, ident))
    inj = pd.concat(rows, ignore_index=True)
    inj = inj[inj["eventTime"] < t0 + pd.Timedelta(days=n_days)]
    lab = pd.DataFrame(lab, columns=["id","subtype","camp_start","camp_end","ident"])
    return pd.concat([df, inj], ignore_index=True), lab
