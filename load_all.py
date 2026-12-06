"""Optional step: parse all 20 flaws.cloud JSON files once and cache them (data/real_all.pkl)."""
import os, pickle, time
from common import REAL, DATA
from real_data import load_cloudtrail
t = time.time(); df, meta = load_cloudtrail(REAL); print(len(df), "events,", len(meta), "actors,", round(time.time() - t), "s", flush=True)
pickle.dump((df, meta), open(os.path.join(DATA, "real_all.pkl"), "wb")); print(df.eventTime.min(), "to", df.eventTime.max())
