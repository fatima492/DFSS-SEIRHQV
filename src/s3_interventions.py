"""Part D of the plan: intervention scenarios in a hypothetical city of 500,000 people, set B with the San Juan phase profile."""
import json, itertools, numpy as np, pandas as pd
from model import *
sj = json.load(open("results/sanjuan.json")); cen = pd.read_csv("results/sj_tfn.csv")["centroid"].to_numpy()
EDGES = [0, 9, 18, 27, 36, 44, 53]; T = 364; h = .1; W = T // 7; RHO = sj["tuning"]["dynamic"]["p"]
ph = lambda w: int(np.searchsorted(EDGES, w % 52, side="right") - 1)
mult = cen / np.mean([cen[ph(w)] for w in range(52)])
md = np.array([mult[ph(d // 7)] for d in range(T + 60)])
VE = .796                                                   # efficacy, Butantan-DV trial: doses = nu S / VE
def rates(x, nu, ka, dyn=True):
    r = np.tile(np.asarray(x, float), (T + 60, 1)); r[:, 0] *= md if dyn else 1.
    r[:, 3] = nu; r[:, 2] = ka; return r
def out(r):
    Y = nsfd(yB, r, cB, h, float(T)); d = Y[::10]; n = T
    doses = (r[:n, 3] * d[:n, 0]).sum() / VE
    cum = (r[:n, 0] * d[:n, 0] * d[:n, 2] / cB[6]).sum()
    return dict(Hmax=Y[:, 3].max(), t_Hmax=Y[:, 3].argmax() * h, bed_days=d[:n, 3].sum(), infections=cum, attack=cum / cB[6], doses=doses, isolation_days=d[:n, 4].sum()), Y
x = vec(B); R = {}
# time-dependent against constant transmission
rows = []
for nm, dy in (("phase-indexed", True), ("constant (season mean)", False)):
    o, Y = out(rates(x, 0., 0., dy)); rows.append(dict(rates=nm, **o)); np.save(f"results/traj_{'dyn' if dy else 'const'}.npy", Y[::10])
pd.DataFrame(rows).to_csv("results/dynamic_vs_constant.csv", index=False)
# intensity grid, constant from day 0
NU, KA = (0, .0005, .001, .0025, .005), (0, .02, .05, .1, .2)
pd.DataFrame([dict(nu=n, kappa=k, **out(rates(x, n, k))[0]) for n in NU for k in KA]).to_csv("results/grid.csv", index=False)
# class -> action map (Section 8.4) and the score of Algorithm 1
ACT = {0: (.0005, 0.), 1: (.001, .05), 2: (.0025, .10), 3: (.005, .20)}
wt, th = sj["exploratory_weights"], sj["exploratory_thresholds"]; q50, q95 = sj["case_quantiles"][0], sj["case_quantiles"][3]
sc = cB[6] / 2217968.                                        # San Juan quantiles per head of population
KI = 1 / 4.5
def score(Y, w, r):
    d = Y[::10]; on = [RHO * cB[2] * d[max(0, 7 * k):7 * k + 7, 1].sum() for k in range(max(0, w - 4), w)]
    m = np.mean(on); D = 7 * w - 1; Rt = r[D, 0] * d[D, 0] / cB[6] / KI
    e1 = np.clip((Rt - 1) / (sj["r95"] - 1), 0, 1); e2 = np.clip((np.log1p(m / sc) - np.log1p(q50)) / (np.log1p(q95) - np.log1p(q50)), 0, 1)
    e3 = (cen[ph(w + 3)] - cen.min()) / (cen.max() - cen.min()); a = sum(on) / sc >= 20
    w1 = np.array(wt) * [a, 1, 1]; return float((w1 * [e1, e2, e3]).sum() / w1.sum())
def triggered(x, act=ACT, lag=0):
    r = rates(x, act[0][0], act[0][1]); cl, sc_ = [0], [np.nan]
    for w in range(1, W):
        Y = nsfd(yB, r, cB, h, 7. * w); s = score(Y, w, r); c = int(np.searchsorted(th, s, side="left")); cl.append(c); sc_.append(s)
        r[7 * w + 7 * lag:, 3], r[7 * w + 7 * lag:, 2] = act[c]
    return r, cl, sc_
strat = {"No intervention": lambda x: rates(x, 0., 0.), "Baseline vaccination only (Low)": lambda x: rates(x, *ACT[0]),
         "Vaccination only, .0025/day": lambda x: rates(x, .0025, 0.), "Isolation only, .10/day": lambda x: rates(x, 0., .10),
         "Constant Moderate": lambda x: rates(x, *ACT[1]), "Constant High": lambda x: rates(x, *ACT[2]),
         "Triggered by Algorithm 1": lambda x: triggered(x)[0], "Triggered, 4-week delay": lambda x: triggered(x, lag=4)[0]}
rows = []; rng = np.random.default_rng(4); chk = [0, 0]
for nm, f in strat.items():
    o, Y = out(f(x)); hs = []
    np.save("results/traj_" + nm.split(",")[0].split("(")[0].strip().replace(" ", "_").replace(".", "") + ("_delay" if "delay" in nm else "") + ".npy", Y[::10])
    for v in itertools.product((0, 1), repeat=4):
        z = rowB(*(cut(t, .5)[i] for t, i in zip(INB.values(), v))); hs.append(out(f(z))[0]["Hmax"])
    for _ in range(10):                                         # interior points must stay inside the vertex range
        s = out(f(rowB(*(rng.uniform(*cut(t, .5)) for t in INB.values()))))[0]["Hmax"]; chk[0] += 1; chk[1] += not (min(hs) <= s <= max(hs))
    rows.append(dict(strategy=nm, **o, Hmax_lo=min(hs), Hmax_hi=max(hs)))
d = pd.DataFrame(rows); d["Hmax_reduction"] = 1 - d.Hmax / d.Hmax[0]; d["infections_averted"] = 1 - d.infections / d.infections[0]; d.to_csv("results/strategies.csv", index=False)
r, cl, s = triggered(x); pd.DataFrame(dict(week=range(W), score=s, cls=cl)).to_csv("results/triggered_timeline.csv", index=False)
r, cl4, s4 = triggered(x, lag=4)
json.dump(dict(mult=mult.tolist(), weeks_by_class=np.bincount(cl, minlength=4).tolist(), weeks_by_class_delay=np.bincount(cl4, minlength=4).tolist(), rho=RHO, interior_check=dict(n=chk[0], outside=int(chk[1]))), open("results/interventions.json", "w"), indent=1)
