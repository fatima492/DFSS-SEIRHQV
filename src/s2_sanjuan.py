"""Parts A, B, C of the plan: DFSS estimation, forecasts and risk classification, San Juan."""
import json, numpy as np, pandas as pd
from numba import njit
from model import *
SP, T1, KI = 1 / 5.9, 10, 1 / 4.5
EDGES = [0, 9, 18, 27, 36, 44, 53]
PH = np.array([np.searchsorted(EDGES, w, side="right") - 1 for w in range(53)])   # week index 0..52 -> phase 0..5
HZ = (1, 2, 4, 8)
tr = pd.read_csv("data/san_juan_training_data.csv"); te = pd.read_csv("data/san_juan_testing_data.csv")
te = te[te.season.isin(["2009/2010", "2010/2011", "2011/2012", "2012/2013"])]
df = pd.concat([tr, te], ignore_index=True)
assert (pd.to_datetime(df.week_start_date).diff().dt.days.dropna().between(6, 9)).all()
y = df.total_cases.to_numpy(float); ntr = len(tr)
sw = df.season_week.to_numpy(int) - 1; seas = pd.factorize(df.season)[0]; nS = seas.max() + 1; nStr = seas[:ntr].max() + 1
POP = pd.read_csv("data/san_juan_population_data.csv").set_index("Year")["Estimated_population"]
yr = df.week_start_date.str[:4].astype(int); N = np.interp(yr, POP.index, POP.values)

@njit(cache=True)
def _inv(J, E, KI, sd, Nd, p, T1):
    n = len(J); I = np.empty(n); I[0] = J[0] / KI
    for t in range(1, n): I[t] = (I[t - 1] + J[t]) / (1 + KI)
    F = np.empty(n)
    for t in range(n - 1): F[t] = max(E[t + 1] - E[t] + J[t], 0)
    F[n - 1] = J[n - 1]
    s = np.empty(n); s[0] = 1.
    for t in range(1, n):
        dep = F[min(t - 1 + T1, n - 1)]                       # infections on day t-1 enter E tau1 days later
        s[t] = 1. if sd[t] != sd[t - 1] else max(s[t - 1] - dep / (p * Nd[t]), .02)
    return I, s, F

def invert(yv, sv, Nv, p):
    """Daily E, I, s and inflow F from weekly cases (reported-case units)."""
    v = np.maximum(yv, .5); n = len(v)
    sm = np.convolve(np.r_[0, v, 0], np.ones(3), "valid") / np.convolve(np.r_[0, np.ones(n), 0], np.ones(3), "valid")
    J = np.interp(np.arange(7 * n), 7 * np.arange(n) + 3, sm / 7); E = J / SP
    I, s, F = _inv(J, E, KI, np.repeat(sv, 7), np.repeat(Nv, 7), p, T1)
    return E, I, s, F

@njit(cache=True)
def _fwd(q, fac, Eo, Io, so, hist, swo, Nw, p, PH, SP, KI, T1, H):
    """Weekly onsets for H days ahead of the origin; hist = s*I on the last T1 days."""
    S_h = np.empty(T1 + H); S_h[:T1] = hist; wk = np.zeros(H // 7)
    for t in range(H):
        sw_i = (swo + 1 + (t - T1) // 7) % 52                  # season week of the infection day t - T1
        Eo = (Eo + q[PH[sw_i]] * fac * S_h[t]) / (1 + SP); Io = (Io + SP * Eo) / (1 + KI)
        swn = swo + 1 + t // 7
        if swn % 52 == 0 and t % 7 == 0: so = 1.
        so = max(so - q[PH[swn % 52]] * fac * so * Io / (p * Nw), .02); S_h[T1 + t] = so * Io
        wk[t // 7] += SP * Eo
    return wk

def weekly_ratio(E, I, s, F):
    """numerator and denominator of b by infection week"""
    n = len(E) // 7; num = np.zeros(n); den = np.zeros(n); fT = np.append(F[T1:], np.full(T1, np.nan)); sI = s * I
    return fT.reshape(n, 7).sum(1), sI.reshape(n, 7).sum(1)

def tfns(num, den, use, static=False):
    out = np.empty((6, 3))
    if static:
        # pooled over phases: one value per season and phase, no phase index
        b = [num[m].sum() / den[m].sum() for q in use for k in range(6) for m in [(seas[:len(num)] == q) & (PH[sw[:len(num)]] == k)]]
        out[:] = np.percentile(b, [10, 50, 90]); return out
    for k in range(6):
        b = [num[m].sum() / den[m].sum() for q in use for m in [(seas[:len(num)] == q) & (PH[sw[:len(num)]] == k)]]
        out[k] = np.percentile(b, [10, 50, 90])
    return out

def forecast(w, T, phi, p, full=False):
    """Forecast from the end of week w. Only y[:w+1] is read."""
    lo = max(0, w - 60)
    E, I, s, F = invert(y[lo:w + 1], seas[lo:w + 1], N[lo:w + 1], p)
    n = w + 1 - lo; num, den = weekly_ratio(E, I, s, F)
    last = n - 2                                    # weeks whose tau1-shifted inflow is complete: 7*(n-2)+T1 <= 7n-... 
    rw = np.arange(max(0, last - 4), last)          # last 4 estimable weeks
    brec = num[rw].sum() / den[rw].sum()
    cen = T.mean(1); phw = PH[sw[lo + rw]]; ref = (cen[phw] * den[rw]).sum() / den[rw].sum()
    fac = (max(brec, 1e-3) / ref) ** phi
    hist = s[-T1:] * I[-T1:]
    preds = [_fwd(q, fac, E[-1], I[-1], s[-1], hist, sw[w], N[w], p, PH, SP, KI, T1, 7 * max(HZ)) for q in (T[:, 0], cen, T[:, 2])]
    P = np.array(preds)
    return (P[:, [h - 1 for h in HZ]], brec) if not full else (P, brec)

GP = (.005, .01, .02, .05, .1, 1.); GF = (0, .25, .5, .75, 1.)
def lmae(p, o): return np.abs(np.log1p(p) - np.log1p(o))
def tune(static):
    best = {}
    for p in GP:
        E, I, s, F = invert(y[:ntr], seas[:ntr], N[:ntr], p); num, den = weekly_ratio(E, I, s, F)
        num[-2:] = 0; den[-2:] = 0
        TT = {q: tfns(num, den, [r for r in range(nStr) if r != q], static) for q in range(nStr)}
        for phi in GF:
            e = [lmae(forecast(w, TT[seas[w]], phi, p)[0][1, 2], y[w + 4]) for w in range(12, ntr - 4)]
            best[(p, phi)] = float(np.mean(e))
    return best
res = {}
tD, tS = tune(False), tune(True)
pD, fD = min(tD, key=tD.get); pS, fS = min(tS, key=tS.get)
res["tuning"] = dict(dynamic=dict(p=pD, phi=fD, loso_logMAE=tD[(pD, fD)]), static=dict(p=pS, phi=fS, loso_logMAE=tS[(pS, fS)]))
pd.DataFrame([(k[0], k[1], tD[k], tS[k]) for k in tD], columns=["p", "phi", "dynamic", "static"]).to_csv("results/sj_tuning.csv", index=False)
def fit(p, static):
    E, I, s, F = invert(y[:ntr], seas[:ntr], N[:ntr], p); num, den = weekly_ratio(E, I, s, F); num[-2:] = 0; den[-2:] = 0
    return tfns(num, den, range(nStr), static), num, den
TD, num, den = fit(pD, False); TS, *_ = fit(pS, True)
pd.DataFrame(np.c_[TD, TD.mean(1), TD / KI, TD.mean(1) / KI], columns=["l", "m", "n", "centroid", "R_l", "R_m", "R_n", "R_centroid"], index=[f"phase{k+1}" for k in range(6)]).to_csv("results/sj_tfn.csv")
res["static_tfn"] = TS[0].tolist()
# ---- test ----
med = np.array([np.median(y[:ntr][sw[:ntr] == k]) if (sw[:ntr] == k).any() else np.nan for k in range(53)])
rows = []
for w in range(ntr - 1, len(y) - 1):
    fd, br = forecast(w, TD, fD, pD); fs, _ = forecast(w, TS, fS, pS)
    for j, h in enumerate(HZ):
        if w + h < len(y):
            rows.append((w, df.season[w + h], h, y[w + h], fd[1, j], fd[0, j], fd[2, j], fs[1, j], fs[0, j], fs[2, j], y[w], med[sw[w + h]], br / KI))
f = pd.DataFrame(rows, columns=["origin", "season", "h", "obs", "dyn", "dyn_lo", "dyn_hi", "stat", "stat_lo", "stat_hi", "persist", "seasonal", "Rrec"])
f.to_csv("results/sj_forecasts.csv", index=False)
rng = np.random.default_rng(2027)
def boot(x, B=2000, L=13):
    n = len(x); st = rng.integers(0, n - L + 1, (B, int(np.ceil(n / L))))
    ix = (st[..., None] + np.arange(L)).reshape(B, -1)[:, :n]; return ix
summ, dif = [], []
for h in HZ:
    g_ = f[f.h == h].reset_index(drop=True); ix = boot(g_.obs)
    for m in ("dyn", "stat", "persist", "seasonal"):
        L = lmae(g_[m], g_.obs).to_numpy(); A_ = np.abs(g_[m] - g_.obs).to_numpy(); bb = L[ix].mean(1)
        cov = ((g_.obs >= g_[m + "_lo"]) & (g_.obs <= g_[m + "_hi"])).mean() if m in ("dyn", "stat") else np.nan
        summ.append((h, m, len(g_), L.mean(), *np.percentile(bb, [2.5, 97.5]), A_.mean(), cov))
        if m != "dyn":
            D = lmae(g_.dyn, g_.obs).to_numpy() - L; dif.append((h, "dyn-" + m, D.mean(), *np.percentile(D[ix].mean(1), [2.5, 97.5])))
pd.DataFrame(summ, columns=["h", "method", "n", "logMAE", "lo", "hi", "MAE", "coverage"]).to_csv("results/sj_accuracy.csv", index=False)
pd.DataFrame(dif, columns=["h", "contrast", "diff", "lo", "hi"]).to_csv("results/sj_differences.csv", index=False)
g4 = f[f.h == 4]; pd.DataFrame({m: lmae(g4[m], g4.obs).groupby(g4.season).mean() for m in ("dyn", "stat", "persist", "seasonal")}).to_csv("results/sj_by_season.csv")
# ---- risk classifier ----
def m4(w): return y[w - 3:w + 1].mean()
def f4(w): return y[w + 1:w + 5].mean()
qs = np.quantile(y[:ntr], [.5, .75, .9, .95]); lab = lambda v: np.searchsorted(qs[:3], v, side="right")
W = np.arange(12, len(y) - 4); isT = W >= ntr - 1; isTr = W < ntr - 4
Rr = np.array([forecast(w, TD, fD, pD)[1] / KI for w in W])
r95 = np.percentile(Rr[isTr], 95); cen = TD.mean(1)
e1 = np.clip((Rr - 1) / (r95 - 1), 0, 1); act = np.array([y[w - 3:w + 1].sum() >= 20 for w in W])
c4 = np.array([m4(w) for w in W]); l50, l95 = np.log1p(np.quantile(y[:ntr], .5)), np.log1p(qs[3])
e2 = np.clip((np.log1p(c4) - l50) / (l95 - l50), 0, 1)
e3 = np.array([(cen[PH[(sw[w] + 4) % 52]] - cen.min()) / (cen.max() - cen.min()) for w in W])
S = np.where(act, (e1 + e2 + e3) / 3, (e2 + e3) / 2)
true = np.array([lab(f4(w)) for w in W])
def qwk(a, b):
    O = np.zeros((4, 4)); np.add.at(O, (a, b), 1); w = (np.arange(4)[:, None] - np.arange(4)) ** 2
    Ex = np.outer(O.sum(1), O.sum(0)) / O.sum(); d = (w * Ex).sum(); return 1 - (w * O).sum() / d if d else np.nan
cls = lambda th, s: np.searchsorted(np.asarray(th), s, side="left")
gr = np.round(np.arange(.05, 1, .05), 2)
cand = [(a, b, c) for i, a in enumerate(gr) for j, b in enumerate(gr[i + 1:], i + 1) for c in gr[j + 1:]]
kk = [qwk(true[isTr], cls(t, S[isTr])) for t in cand]; best = cand[int(np.argmax(kk))]
sm = np.array([lab(np.mean([med[(sw[w] + j) % 52] for j in range(1, 5)])) for w in W])
sub = (.20, .45, .70)
C = {"DFSS, submitted thresholds": cls(sub, S), "DFSS, calibrated thresholds": cls(best, S), "Persistence class": np.array([lab(v) for v in c4]), "Seasonal class": sm}
# --- exploratory, added after the planned results were seen (DEVIATIONS.md) ---
grid = [(i / 10, j / 10, (10 - i - j) / 10) for i in range(11) for j in range(11 - i)]
bw = (-9,)
for wt in grid:                                                 # indicator weights and thresholds, training seasons only
    a3 = np.c_[np.where(act, e1, 0), e2, e3]; ww = np.c_[np.where(act, wt[0], 0), np.full(len(W), wt[1]), np.full(len(W), wt[2])]
    if (ww.sum(1) <= 0).any(): continue
    Sw = (a3 * ww).sum(1) / ww.sum(1)
    for t in cand:
        v = qwk(true[isTr], cls(t, Sw[isTr]))
        if v > bw[0]: bw = (v, wt, t, Sw)
C["Exploratory: calibrated weights and thresholds"] = cls(bw[2], bw[3])
res["exploratory_weights"], res["exploratory_thresholds"] = bw[1], bw[2]
E_, I_, s_, F_ = invert(y[:ntr], seas[:ntr], N[:ntr], pD); nu_, de_ = weekly_ratio(E_, I_, s_, F_); nu_[-2:] = 0; de_[-2:] = 0
TT = {q: tfns(nu_, de_, [r for r in range(nStr) if r != q]) for q in range(nStr)}
fc = np.array([forecast(w, TT[seas[w]] if w < ntr else TD, fD, pD, True)[0][1, :4].mean() for w in W])   # training weeks: own season left out
C["Exploratory: class of the DFSS forecast"] = np.array([lab(v) for v in fc])
rw = []; ix = boot(true[isT]); T_ = true[isT]
for nm, c in C.items():
    for part, mk in (("training", isTr), ("test", isT)):
        a, b = true[mk], c[mk]; f1 = []
        for k in range(4):
            tp = ((a == k) & (b == k)).sum(); dn = (a == k).sum() + (b == k).sum(); f1.append(2 * tp / dn if dn else np.nan)
        ci = np.nanpercentile([qwk(T_[i], b[i]) for i in ix], [2.5, 97.5]) if part == "test" else (np.nan, np.nan)
        rw.append((nm, part, mk.sum(), qwk(a, b), *ci, (a == b).mean(), np.nanmean(f1), ((a >= 2) & (b >= 2)).sum() / (a >= 2).sum(), ((a < 2) & (b < 2)).sum() / (a < 2).sum()))
pd.DataFrame(rw, columns=["classifier", "part", "n", "QWK", "lo", "hi", "accuracy", "macroF1", "sens_high", "spec_high"]).to_csv("results/sj_risk.csv", index=False)
cal = C["DFSS, calibrated thresholds"][isT]
rd = {}
z = np.array([qwk(T_[i], C["Exploratory: class of the DFSS forecast"][isT][i]) - qwk(T_[i], C["Persistence class"][isT][i]) for i in ix])
rd["exploratory forecast class minus persistence"] = [qwk(T_, C["Exploratory: class of the DFSS forecast"][isT]) - qwk(T_, C["Persistence class"][isT]), *np.nanpercentile(z, [2.5, 97.5])]
for o in ("DFSS, submitted thresholds", "Persistence class", "Seasonal class"):
    z = np.array([qwk(T_[i], cal[i]) - qwk(T_[i], C[o][isT][i]) for i in ix]); rd[o] = [qwk(T_, cal) - qwk(T_, C[o][isT]), *np.nanpercentile(z, [2.5, 97.5])]
res.update(case_quantiles=qs.tolist(), thresholds=best, train_qwk=float(max(kk)), risk_diff_vs=rd, r95=float(r95),
           class_counts_test=np.bincount(T_, minlength=4).tolist(), inactive_weeks_test=int((~act[isT]).sum()), n_train=ntr, n_test=len(y) - ntr,
           season_totals={df.season[np.argmax(seas == q)]: float(y[seas == q].sum()) for q in range(nS)})
O = np.zeros((4, 4), int); np.add.at(O, (T_, cal), 1); res["confusion_test_calibrated"] = O.tolist()
# threshold sensitivity: share of test classes that change and QWK when each threshold moves by .05
sens = []
for i in range(3):
    for dlt in (-.05, .05):
        t = list(best); t[i] = round(t[i] + dlt, 2)
        if t == sorted(set(t)): sens.append((i + 1, dlt, qwk(T_, cls(t, S[isT])), float((cls(t, S[isT]) != cal).mean())))
res["threshold_sensitivity"] = sens
pd.DataFrame(dict(week=df.week_start_date[W], test=isT, cases=y[W], e1=np.where(act, e1, np.nan), e2=e2, e3=e3, score=S, cls=C["DFSS, calibrated thresholds"], true=true)).to_csv("results/sj_scores.csv", index=False)
json.dump(res, open("results/sanjuan.json", "w"), indent=1, default=float)
