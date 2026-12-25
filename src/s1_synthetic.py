"""Part D of the plan: checks of the theory, sensitivity, schemes, defuzzification, delays."""
import json, itertools, time, numpy as np, pandas as pd
from model import *
R = {}
def one(x): return np.atleast_2d(np.asarray(x, float))
for nm, P, c in (("A", A, cA), ("B", B, cB)):
    x = vec(P); R["R0_" + nm] = r0(x, c)
    if nm == "A":
        cor = [r0(np.array([P["beta"][2], P["gamma"][0], P["kappa"][0], P["nu"][0], P["eta"][0], .4, .2]), c)]
        R["R0_A_max_over_supports"] = cor[0]
# sensitivity: closed form against finite differences, N = Lambda/mu
def r0N(x, c):
    c = c.copy(); c[6] = c[0] / c[1]; return r0(x, c)
xi = vec(B); xi[2] = .1; xi[3] = muB   # set B with active controls: isolation .1/day, nu = mu (half of S0 vaccinated)
rows = []
for nm, x, c in (("A", vec(A), cA), ("B", xi, cB)):
    f0 = r0N(x, c); h = 1e-5
    for i, s in enumerate(["beta", "gamma", "kappa", "nu", "eta"]):
        z = x.copy(); z[i] *= 1 + h; rows.append((nm, s, (r0N(z, c) / f0 - 1) / h))
    for i, s in ((0, "Lambda"), (1, "mu"), (2, "sigma_p"), (7, "tau1")):
        z = c.copy(); z[i] *= 1 + h; rows.append((nm, s, (r0N(x, z) / f0 - 1) / h))
    b, g_, k, nu, e, *_ = x; L, mu, sp, d, *_r = c; K = g_ + k + e + mu + d; t1 = c[7]
    ana = dict(beta=1, gamma=-g_/K, kappa=-k/K, nu=-nu/(nu+mu), eta=-e/K, Lambda=0, sigma_p=mu/(sp+mu), tau1=-mu*t1,
               mu=1-mu/(nu+mu)-mu/(sp+mu)-mu/K-mu*t1)
    R["sens_maxerr_" + nm] = max(abs(v - ana[s]) for n2, s, v in rows if n2 == nm)
pd.DataFrame(rows, columns=["set", "parameter", "index"]).pivot(index="parameter", columns="set", values="index").to_csv("results/sensitivity.csv")
# numerical schemes
xBk = vec(B)
out = []
def Bstress():  # set B with strong isolation, the stiffest dengue setting considered
    x = vec(B); x[2] = 1.0; return x
for nm, x, c, y, T in (("A", vec(A), cA, yA, 300.), ("B", xBk, cB, yB, 300.), ("B, kappa=1", Bstress(), cB, yB, 300.)):
    ref = rk4(y, one(x), c, .001, T)
    chk = rk4(y, one(x), c, .002, T)
    R["ref_selfdiff_" + nm] = float(np.max(np.abs(ref[::2] - chk)))
    Imax = ref[:, 2].max()
    for h in (.1, .5, 1, 1.5, 2, 5, 10):
        for sn, fn in (("Euler", euler), ("RK4", rk4), ("NSFD", nsfd)):
            fn(y, one(x), c, h, h)
            Y = fn(y, one(x), c, float(h), T)
            idx = np.rint(np.arange(len(Y)) * h / .001).astype(int)
            err = np.max(np.abs(Y[:, 2] - ref[idx, 2])) / Imax if np.isfinite(Y).all() else np.inf
            bounded = np.isfinite(Y).all() and np.abs(Y).max() < 10 * c[6]
            out.append((nm, sn, h, Y.min() if np.isfinite(Y).all() else -np.inf, bounded, Y.min() >= -1e-9 if np.isfinite(Y).all() else False, err))
d = pd.DataFrame(out, columns=["set", "scheme", "h", "min_value", "bounded", "nonnegative", "max_rel_err_I"])
d.to_csv("results/schemes.csv", index=False)
# set B at h = 1.5: tau1 = 10 days is not a multiple of the step, so the NSFD scheme works with 9 days; tau1 = 10.5 is a multiple
c = cB.copy(); c[7] = 10.5; ref = rk4(yB, one(xBk), c, .001, 300.); idx = np.rint(np.arange(201) * 1.5 / .001).astype(int)
for sn, fn in (("RK4", rk4), ("NSFD", nsfd)):
    R["err_h1.5_tau10.5_" + sn] = float(np.max(np.abs(fn(yB, one(xBk), c, 1.5, 300.)[:, 2] - ref[idx, 2])) / ref[:, 2].max())
# empirical order of the schemes (delays are multiples of every h used)
for sn, fn in (("Euler", euler), ("RK4", rk4), ("NSFD", nsfd)):
    x, c = one(vec(A)), cA; ref = rk4(yA, x, c, .001, 50.)
    e = [abs(fn(yA, x, c, h, 50.)[-1, 2] - ref[-1, 2]) for h in (.1, .05)]
    R["order_" + sn] = float(np.log2(e[0] / e[1]))
# Theorems: random tests of positivity, boundedness of W and Lyapunov decrease in the scheme
rng = np.random.default_rng(1); viol = dict(pos=0, bound=0, gas=0); ngas = 0; M = 2000
for _ in range(M):
    x = rng.uniform(.01, 1, 7); x[3] = 10 ** rng.uniform(-5, 0); x[0] = rng.uniform(.01, 4); mu = 10 ** rng.uniform(-4, -1); L = rng.uniform(1, 10); N = L / mu
    c = np.array([L, mu, rng.uniform(.05, 1), *rng.uniform(0, .05, 3), N, rng.uniform(0, 20), rng.uniform(0, 40)])
    h = 10 ** rng.uniform(-1, 2); y = rng.dirichlet(np.ones(7)) * N * rng.uniform(.1, 1)
    n = 400; Y = nsfd(y, one(x), c, h, n * h); viol["pos"] += Y.min() < 0
    viol["bound"] += Y.sum(1).max() > max(y.sum(), N) * (1 + 1e-9)
    if r0(x, c) < .95:
        ngas += 1; psi = (1 - np.exp(-mu * h)) / mu; Y = nsfd(y, one(x), c, h, h * int(np.clip(2e4 / psi, 400, 200000)))
        viol["gas"] += Y[-1, 1:3].max() > 1e-6 * N
R["random_tests"] = dict(n=M, n_R0_below_0_95=ngas, **{k: int(v) for k, v in viol.items()})
# defuzzification
def summary(x, c, y, T=1000):
    Y = nsfd(y, one(x), c, .1, float(T))          # h = 0.1 day: error of the peak about 1 %
    return Y[:, 3].max(), Y[:, 3].argmax() * .1, Y[:, 2].max(), (Y[0, 0] - Y[-1, 0]) / c[6]
def alpha_prop(P, c, y, fixed_ctl=True):
    rowsa = []
    dep = P is B                                  # set B: R0 is the fuzzy input and beta is derived from it
    Q = INB if dep else P; free = [k for k in Q if Q[k][2] > Q[k][0]]
    for a in np.linspace(0, 1, 11):
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for v in itertools.product((0, 1), repeat=len(free)):
            z = [cut(Q[k], a)[v[free.index(k)]] if k in free else Q[k][1] for k in Q]
            x = rowB(*z) if dep else np.array(z)
            s = summary(x, c, y); s = np.array([r0(x, c), s[0], s[3]])
            lo, hi = np.minimum(lo, s), np.maximum(hi, s)
        rowsa.append((a, *lo, *hi))
    return pd.DataFrame(rowsa, columns=["alpha", "R0_lo", "H_lo", "AR_lo", "R0_hi", "H_hi", "AR_hi"])
rows = []
for nm, P, c, y in (("A", A, cA, yA), ("B", B, cB, yB)):
    ap = alpha_prop(P, c, y); ap.to_csv(f"results/alpha_{nm}.csv", index=False)
    for dn, f in DEFUZZ.items():
        x = vecB(f) if nm == "B" else vec(P, f); s = summary(x, c, y)
        rows.append((nm, dn, r0(x, c), s[0], s[1], s[3], "", "", "", ""))
    mid = {k: np.trapezoid((ap[k + "_lo"] + ap[k + "_hi"]) / 2, ap.alpha) for k in ("R0", "H", "AR")}
    rows.append((nm, "alpha-cut propagation, defuzzified output", mid["R0"], mid["H"], np.nan, mid["AR"], ap.H_lo[0], ap.H_hi[0], ap.H_lo[5], ap.H_hi[5]))
pd.DataFrame(rows, columns=["set", "method", "R0", "Hmax", "t_Hmax", "attack", "H_support_lo", "H_support_hi", "H_half_lo", "H_half_hi"]).to_csv("results/defuzz.csv", index=False)
# set B: how the result depends on which quantities are fuzzy (peak of H after propagation and defuzzification)
def alt(kind):
    lo, hi, rl, rh = [], [], [], []
    ks = ["beta", "gamma", "eta", "gammaH"]
    for a in np.linspace(0, 1, 11):
        hs, rs = [], []
        for v in itertools.product((0, 1), repeat=4 if kind == "independent beta" else 1):
            if kind == "independent beta": z = dict(zip(ks, (cut(B[k], a)[i] for k, i in zip(ks, v)))); x = np.array([z["beta"], z["gamma"], 0., 0., z["eta"], .2, z["gammaH"]])
            else: x = rowB(cut(R0T, a)[v[0]], *(centroid(INB[k]) for k in ("gamma", "eta", "gammaH")))
            hs.append(summary(x, cB, yB)[0]); rs.append(r0(x, cB))
        lo.append(min(hs)); hi.append(max(hs)); rl.append(min(rs)); rh.append(max(rs))
    return dict(H=float(np.trapezoid((np.array(lo) + hi) / 2, np.linspace(0, 1, 11))), R0_support=[rl[0], rh[0]])
R["fuzzy_inputs_alternatives"] = {k: alt(k) for k in ("independent beta", "R0 only")}
# are the vertices enough? random interior points of the box must stay inside the vertex range
al = pd.read_csv("results/alpha_B.csv"); rng = np.random.default_rng(3); bad = 0; npt = 0
for j in (0, 3, 5, 8):
    for _ in range(100):
        s = summary(rowB(*(rng.uniform(*cut(t, al.alpha[j])) for t in INB.values())), cB, yB)[0]; npt += 1
        bad += not (al.H_lo[j] * (1 - 1e-9) <= s <= al.H_hi[j] * (1 + 1e-9))
R["interior_check"] = dict(n=npt, outside=int(bad))
# delays
rows = []
for t1 in (0, 5, 8, 10, 12, 15):
    c = cB.copy(); c[7] = t1; x = vec(B); s = summary(x, c, yB); Y = nsfd(yB, one(x), c, .1, 1000.)
    rows.append(("tau1", t1, r0(x, c), Y[:, 2].max(), Y[:, 2].argmax() * .1, s[0], s[3], Y[-1, 6]))
for t2 in (0, 14, 28, 42):
    c = cB.copy(); c[8] = t2; x = vec(B); x[3] = .002; Y = nsfd(yB, one(x), c, .1, 1000.); s = summary(x, c, yB)
    rows.append(("tau2 (nu=.002)", t2, r0(x, c, NB), Y[:, 2].max(), Y[:, 2].argmax() * .1, s[0], s[3], Y[1500, 6]))
pd.DataFrame(rows, columns=["delay", "days", "R0", "Imax", "t_Imax", "Hmax", "susceptible_drop", "V"]).to_csv("results/delays.csv", index=False)
json.dump(R, open("results/synthetic.json", "w"), indent=1, default=float)
