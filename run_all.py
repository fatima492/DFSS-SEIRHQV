"""Runs the whole analysis (about 1-2 minutes), checks that the plan was not edited,
and compares the new numbers with those printed in the paper (expected_numbers.json)."""
import hashlib, json, os, subprocess, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
h = hashlib.sha256(open("ANALYSIS_PLAN.md", "rb").read()).hexdigest()
assert h == open("ANALYSIS_PLAN.sha256").read().split()[0], "analysis plan changed"
for d in ("results", "figures"): os.makedirs(d, exist_ok=True)
for s in ("s1_synthetic", "s2_sanjuan", "s3_interventions", "s4_figures", "s5_numbers"):
    print("running", s, flush=True); subprocess.run([sys.executable, f"src/{s}.py"], check=True, env={**os.environ, "PYTHONPATH": "src"})
old, new = (json.load(open(f)) for f in ("expected_numbers.json", "results/numbers.json"))
diff = {k: (v, new.get(k)) for k, v in old.items() if new.get(k) != v}
print("done:", len(old), "numbers in the paper,", len(diff), "differ", diff or "")
