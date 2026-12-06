"""
CloudTrail-schema data generator (documented stand-in for flaws.cloud and the IEEE DataPort dataset).

Domain 'R'  : real-world-like logs (noisy, heavy-tailed, unlabelled in practice; ground truth kept only for evaluation)
Domain 'S'  : synthetic, labelled (Low / Medium / High risk) - parameters interpolate between the R generator and a
              'clean synthetic' parameter set through the shift-intensity knob lam in [0, 1].
Every record carries the CloudTrail fields used by the pipeline:
eventTime, eventName, eventSource, userIdentity (id, type), errorCode.
"""
import numpy as np, pandas as pd

G = {
 "s3":   ["ListBuckets","GetObject","PutObject","ListObjects","GetBucketAcl","HeadBucket"],
 "ec2":  ["DescribeInstances","DescribeSecurityGroups","DescribeVolumes","DescribeSnapshots","RunInstances","StartInstances"],
 "lam":  ["ListFunctions","GetFunction","Invoke"],
 "logs": ["DescribeLogGroups","PutMetricData","GetMetricData"],
 "kms":  ["ListKeys","Decrypt","GenerateDataKey"],
 "sm":   ["GetSecretValue","ListSecrets"],
 "iamr": ["ListRoles","GetRole","ListUsers","GetUser","ListAttachedRolePolicies","GetPolicy","ListPolicies","ListAccessKeys","GetAccountSummary"],
 "sens": ["CreateRole","AttachRolePolicy","PutRolePolicy","CreatePolicyVersion","AddUserToGroup","UpdateAssumeRolePolicy","CreateLoginProfile","UpdateLoginProfile"],
 "sts":  ["GetCallerIdentity","GetSessionToken"],
 "assume": ["AssumeRole"],
 "evas": ["CreateAccessKey","AttachUserPolicy","PutUserPolicy","CreatePolicy","SetDefaultPolicyVersion","UpdateUser"],
}
SVC = {}
for g, names in G.items():
    src = {"s3":"s3","ec2":"ec2","lam":"lambda","logs":"logs","kms":"kms","sm":"secretsmanager",
           "iamr":"iam","sens":"iam","sts":"sts","assume":"sts","evas":"iam"}[g]
    for n in names: SVC[n] = src + ".amazonaws.com"
SENSITIVE = {"CreateRole","AttachRolePolicy","PutRolePolicy","AssumeRole","CreatePolicyVersion","AddUserToGroup",
             "UpdateAssumeRolePolicy","PassRole","CreateLoginProfile","UpdateLoginProfile"}
SVC["PassRole"] = "iam.amazonaws.com"

# archetype parameters: mu (events/active day), sig (log-sd), vocab weights, pb (P(hour in 08-17)), err, wd/we activity prob
ARCH = {
 "service_role": dict(mu=14, sig=0.9, vocab=dict(s3=.35,logs=.2,kms=.15,lam=.1,ec2=.1,sts=.05,assume=.05), pb=.35, err=.01, wd=.95, we=.92),
 "human_admin":  dict(mu=22, sig=0.8, vocab=dict(iamr=.25,ec2=.15,s3=.15,sens=.06,assume=.04,lam=.08,kms=.05,sm=.05,logs=.05,sts=.06,evas=.06), pb=.90, err=.03, wd=.85, we=.10),
 "developer":    dict(mu=30, sig=0.9, vocab=dict(s3=.25,ec2=.2,lam=.15,logs=.1,iamr=.1,kms=.05,sm=.05,sts=.05,assume=.04,sens=.01), pb=.85, err=.06, wd=.80, we=.08),
 "ci_pipeline":  dict(mu=40, sig=0.7, vocab=dict(sens=.08,assume=.12,ec2=.2,s3=.2,lam=.2,logs=.1,iamr=.1), hours=[2,3,14,15], pb=.0, err=.02, wd=.70, we=.50),
 "scanner_bot":  dict(mu=60, sig=1.1, vocab=dict(s3=.6,ec2=.1,iamr=.1,sts=.2), pb=.25, err=.45, wd=.35, we=.35),
 "ctf_player":   dict(mu=90, sig=0.8, vocab=dict(iamr=.25,s3=.2,ec2=.15,lam=.1,sm=.1,kms=.05,sts=.1,sens=.02,assume=.03), pb=.35, err=.30, wd=.15, we=.15),
}
# 'clean synthetic' counterpart used to build the S domain (low dispersion, regular hours, low error, narrow vocabularies)
CLEAN = {
 "service_role": dict(mu=12, sig=0.25, vocab=dict(s3=.5,logs=.3,kms=.1,lam=.1), pb=.55, err=.003, wd=1.0, we=1.0),
 "human_admin":  dict(mu=20, sig=0.25, vocab=dict(iamr=.4,ec2=.2,s3=.2,sens=.04,assume=.02,lam=.14), pb=.98, err=.01, wd=.98, we=.02),
 "developer":    dict(mu=28, sig=0.25, vocab=dict(s3=.3,ec2=.3,lam=.2,logs=.1,iamr=.1), pb=.97, err=.015, wd=.98, we=.02),
 "ci_pipeline":  dict(mu=35, sig=0.2, vocab=dict(sens=.12,assume=.15,ec2=.25,s3=.25,lam=.23), hours=[2,3,14,15], pb=.0, err=.005, wd=.9, we=.8),
}

def _blend(a, b, lam):
    out = {}
    for k, v in a.items():
        if k in ("vocab", "hours"):
            out[k] = v
        else:
            out[k] = (1 - lam) * v + lam * b.get(k, v)
    vocab = {}
    keys = sorted(set(a["vocab"]) | set(b["vocab"]))   # sorted: set order of strings varies between Python runs
    for k in keys: vocab[k] = (1 - lam) * a["vocab"].get(k, 0) + lam * b["vocab"].get(k, 0)
    out["vocab"] = vocab
    if "hours" in a: out["hours"] = a["hours"]
    return out

class Gen:
    def __init__(self, seed, n_days, start="2020-03-02"):
        self.rng = np.random.default_rng(seed); self.n_days = n_days
        self.t0 = pd.Timestamp(start)  # Monday
        self.rows = []

    def _vocab_sample(self, vocab, n):
        gs = list(vocab); p = np.array([vocab[g] for g in gs], float); p /= p.sum()
        gi = self.rng.choice(len(gs), size=n, p=p)
        names = np.empty(n, dtype=object)
        for j, g in enumerate(gs):
            idx = np.where(gi == j)[0]
            if len(idx):
                pool = G[g]
                w = 1.0 / np.arange(1, len(pool) + 1)   # Zipf-like within group
                names[idx] = self.rng.choice(pool, size=len(idx), p=w / w.sum())
        return names

    def _hours(self, par, n):
        if "hours" in par:
            return self.rng.choice(par["hours"], size=n)
        biz = self.rng.random(n) < par["pb"]
        return np.where(biz, self.rng.integers(8, 18, n), self.rng.integers(0, 24, n))

    def add(self, ident, itype, day, names, hours, err_p, minutes=None):
        n = len(names)
        if n == 0: return
        mins = self.rng.integers(0, 60, n) if minutes is None else minutes
        secs = self.rng.integers(0, 60, n)
        t = self.t0 + pd.to_timedelta(day * 1440 + np.asarray(hours) * 60 + mins, unit="m") + pd.to_timedelta(secs, unit="s")
        err = self.rng.random(n) < err_p
        self.rows.append(pd.DataFrame({"eventTime": t, "id": ident, "type": itype, "eventName": names, "err": err}))

    def archetype_events(self, ident, par, itype, day_range=None, intensity=1.0, active_scale=1.0):
        days = range(self.n_days) if day_range is None else day_range
        sigma = par["sig"]; mu = par["mu"] * intensity
        scale = np.exp(self.rng.normal(0, 0.5 * (0.5 + sigma)))   # heterogeneity between identities
        for d in days:
            dow = (self.t0 + pd.Timedelta(days=int(d))).dayofweek
            pa = (par["wd"] if dow < 5 else par["we"]) * active_scale
            if self.rng.random() > pa: continue
            n = int(max(1, np.round(np.exp(self.rng.normal(np.log(mu * scale + 1e-9) - sigma ** 2 / 2, sigma)))))
            names = self._vocab_sample(par["vocab"], n)
            hrs = self._hours(par, n)
            self.add(ident, itype, d, names, hrs, par["err"])

    # ---------------- attackers ----------------
    def attacker(self, ident, par_cover, campaign, subtype, itype="IAMUser"):
        c0, c1 = campaign
        self.archetype_events(ident, par_cover, itype, intensity=0.4)   # benign cover behaviour
        off_hrs = np.array([0,1,2,3,4,5,20,21,22,23])
        for d in range(c0, c1):
            if subtype == "classic":
                if self.rng.random() < 0.8:                         # recon burst
                    n = int(self.rng.integers(25, 80))
                    names = self._vocab_sample(dict(iamr=.5, ec2=.2, s3=.15, sts=.15), n)
                    hrs = np.where(self.rng.random(n) < .6, self.rng.choice(off_hrs, n), self.rng.integers(8, 18, n))
                    self.add(ident, itype, d, names, hrs, 0.28)
                if self.rng.random() < 0.55:                        # escalation chain inside < 1 hour
                    h = int(self.rng.choice(off_hrs)); m0 = int(self.rng.integers(0, 20))
                    chain = np.array(["CreateRole","AttachRolePolicy","AssumeRole"], dtype=object)
                    mins = np.array([m0, m0 + int(self.rng.integers(3, 15)), m0 + int(self.rng.integers(16, 38))])
                    self.add(ident, itype, d, chain, np.full(3, h), 0.0, minutes=mins)
                    k = int(self.rng.integers(1, 4))
                    self.add(ident, itype, d, self._vocab_sample(dict(sens=.5, assume=.3, sm=.2), k), np.full(k, h), 0.05)
                    nx = int(self.rng.integers(30, 140))            # exfiltration burst
                    names = self._vocab_sample(dict(s3=.6, sm=.25, kms=.15), nx)
                    self.add(ident, itype, d, names, np.full(nx, (h + 1) % 24), 0.04)
            else:  # evasive: slow and low, unlisted equivalents, business-hour mimicry, spaced steps
                if self.rng.random() < 0.65:
                    n = int(self.rng.integers(8, 25))
                    names = self._vocab_sample(dict(iamr=.35, evas=.3, ec2=.1, s3=.1, lam=.1, sm=.05), n)
                    hrs = np.where(self.rng.random(n) < .75, self.rng.integers(8, 18, n), self.rng.integers(0, 24, n))
                    self.add(ident, itype, d, names, hrs, 0.12)
                if self.rng.random() < 0.18:
                    n = int(self.rng.integers(1, 3))
                    self.add(ident, itype, d, self._vocab_sample(dict(assume=.6, sens=.4), n), self.rng.integers(8, 18, n), 0.0)
                if self.rng.random() < 0.15:
                    nx = int(self.rng.integers(10, 40))
                    self.add(ident, itype, d, self._vocab_sample(dict(s3=.7, sm=.3), nx), self.rng.integers(6, 22, nx), 0.03)

    def frame(self):
        df = pd.concat(self.rows, ignore_index=True)
        df["eventSource"] = df["eventName"].map(SVC)
        df["errorCode"] = np.where(df["err"], "AccessDenied", "")
        df = df.drop(columns=["err"]).sort_values(["id", "eventTime"]).reset_index(drop=True)
        return df


def make_R(seed=7, n_days=84, n_id=700):
    g = Gen(seed, n_days); rng = g.rng
    mix = dict(service_role=.33, human_admin=.09, developer=.24, ci_pipeline=.09, scanner_bot=.07, ctf_player=.05, attacker=.13)
    names = list(mix); counts = np.round(np.array(list(mix.values())) * n_id).astype(int)
    meta = []; ident = 0
    for a, c in zip(names, counts):
        for _ in range(c):
            ident += 1
            itype = "IAMUser" if a in ("human_admin","developer","ctf_player","attacker") else ("AssumedRole" if a in ("service_role","ci_pipeline") else "AWSAccount")
            if a == "attacker":
                sub = "classic" if rng.random() < 0.6 else "evasive"
                length = int(rng.integers(21, 49)); c0 = int(rng.integers(14, n_days - length + 1))
                camp = (c0, min(n_days, c0 + length))
                cover = ARCH[rng.choice(["developer","human_admin"])]
                g.attacker(ident, cover, camp, sub, itype)
                meta.append((ident, a, sub, camp[0], camp[1]))
            else:
                g.archetype_events(ident, ARCH[a], itype)
                meta.append((ident, a, "", -1, -1))
    meta = pd.DataFrame(meta, columns=["id", "archetype", "subtype", "camp_start", "camp_end"])
    return g.frame(), meta, g.t0


def make_S(seed=11, n_days=28, n_id=2400, lam=0.8, label_noise=0.02):
    g = Gen(seed, n_days); rng = g.rng
    n0, n1 = int(.72 * n_id), int(.20 * n_id)
    classes = np.array([0] * n0 + [1] * n1 + [2] * (n_id - n0 - n1)); rng.shuffle(classes)
    meta = []
    for i, c in enumerate(classes, start=1):
        sub = ""
        if c == 0:
            a = rng.choice(["service_role","developer","human_admin"], p=[.4,.4,.2])
            par = _blend(ARCH[a], CLEAN[a], lam); g.archetype_events(i, par, "IAMUser")
        elif c == 1:      # over-permissive / misconfigured: heavy sensitive API use in business hours, broad service span
            base = _blend(ARCH["ci_pipeline"], CLEAN["ci_pipeline"], lam); base["hours"] = list(range(8, 18))
            base["vocab"] = dict(sens=.12, assume=.14, iamr=.1, ec2=.14, s3=.14, lam=.12, sm=.06, kms=.06, evas=.04, logs=.08)
            base["err"] = (1 - lam) * .10 + lam * .03
            g.archetype_events(i, base, "AssumedRole")
        else:             # high risk: escalation chains, off-hours, access errors
            sub = "classic" if rng.random() < 0.7 else "evasive"
            cover = _blend(ARCH["developer"], CLEAN["developer"], lam)
            g.attacker(i, cover, (0, n_days), sub)
        meta.append((i, ["low","medium","high"][c], sub, -1, -1))
    meta = pd.DataFrame(meta, columns=["id","archetype","subtype","camp_start","camp_end"])
    y = classes.copy()
    flip = rng.random(n_id) < label_noise
    y[flip] = np.clip(y[flip] + rng.choice([-1, 1], flip.sum()), 0, 2)
    meta["y"] = y
    return g.frame(), meta, g.t0
