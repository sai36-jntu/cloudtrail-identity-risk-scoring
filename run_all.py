"""Runs the whole analysis in order. Usage:  python run_all.py   (about 30-40 minutes on one CPU core)
Inputs : the 20 flaws.cloud JSON files in  data/flaws/   (or set FLAWS_PATH)
Outputs: out/*.json, out/*.pkl (results)  and  figs/*.png (all thesis figures)"""
import subprocess, sys, time, os
here = os.path.dirname(os.path.abspath(__file__))
STEPS = ["load_all.py",    # parse the 20 JSON files once and cache
         "common.py",      # features, attack injection, windows, real+synthetic domains -> out/data.pkl
         "run_sup.py",     # E2  supervised models on the synthetic domain  -> out/sup.json, sup.pkl
         "run_unsup.py",   # E1  unsupervised detectors on the real logs    -> out/unsup.json
         "run_fusion.py",  # E3/E4 shift diagnostics + fusion pipelines     -> out/fusion.json
         "run_extra.py",   # E5-E7 shift sweep, rules baseline, ablation, SHAP -> out/extra.json
         "figs_a.py", "figs_b.py"]  # all figures -> figs/
for s in STEPS:
    t = time.time(); print(f"=== {s}", flush=True)
    r = subprocess.run([sys.executable, os.path.join(here, s)], cwd=here)
    if r.returncode: sys.exit(f"{s} failed")
    print(f"    done in {time.time()-t:.0f}s", flush=True)
print("All steps finished. Results in out/, figures in figs/.")
