"""All data figures of the revised manuscript. Every value is computed here or read from results/."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from model import *
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left",
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "figure.constrained_layout.use": True, "lines.linewidth": 1.3})
BL, OR, GR, PU, RD, GY = "#0072B2", "#D55E00", "#009E73", "#8E5AA8", "#A3123A", "#6B6B6B"
SV = "figures/"; one = np.atleast_2d
def let(ax, s): ax.text(-.02, 1.04, f"({s})", transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")
def save(fig, n): fig.savefig(SV + n); plt.close(fig)

# 1 membership functions, set A, and a generic TFN
fig, a = plt.subplots(1, 2, figsize=(7, 2.7), width_ratios=[1.5, 1])
for k, lb, cc, ls in (("beta", r"$\beta$ transmission", OR, "-"), ("gamma", r"$\gamma$ recovery", GR, "--"), ("kappa", r"$\kappa$ quarantine", BL, "-."), ("nu", r"$\nu$ vaccination", PU, ":"), ("eta", r"$\eta$ hospitalization", RD, "-"), ("alpha", r"$\alpha$ release", GY, "--"), ("gammaH", r"$\gamma_H$ hospital recovery", "k", ":")):
    a[0].plot(A[k], [0, 1, 0], color=cc, ls=ls, label=lb)
a[0].set_xlabel("Rate $x$ (per day)"); a[0].set_ylabel("Membership"); a[0].set_ylim(0, 1.05); a[0].set_xlim(0, .85); a[0].set_title("Fuzzy rates of Set A"); let(a[0], "a")
a[1].plot([0, .2, .55, .85, 1], [0, 0, 1, 0, 0], color=BL); a[1].fill([.2, .55, .85], [0, 1, 0], color="#CFE3F2"); a[1].plot([.55, .55], [0, 1], color=GY, ls=":", lw=1)
a[1].set_xticks([.2, .55, .85], ["$l$", "$m$", "$n$"]); a[1].set_xlabel("$x$"); a[1].set_ylim(0, 1.05); a[1].set_title("Generic triangular fuzzy number"); let(a[1], "b"); a[1].text(.03, .93, r"$\tilde{A}=(l,m,n)$", fontsize=8)
h_, l_ = a[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="outside upper center", ncols=4); save(fig, "fig1_membership.png")

# 2 flow diagram: every arrow is one term of the model equations, drawn from box edge to box edge
fig, ax = plt.subplots(figsize=(7, 3.1)); ax.axis("off"); ax.set_xlim(0, 14.6); ax.set_ylim(-.2, 6.6)
P = dict(S=(2, 3.2), E=(5.5, 3.2), I=(8.4, 3.2), R=(12.6, 3.2), V=(2, .9), H=(10.5, 5.2), Q=(10.5, 1.2)); W, G = .88, .45
nmz = dict(S="Susceptible", E="Exposed", I="Infected", R="Recovered", V="Vaccinated", H="Hospitalized", Q="Quarantined")
col = dict(S="#CFE3F2", E="#FBE0C5", I="#F3C9CF", R="#CDE9DF", V="#F6EFC0", H="#E3D5EC", Q="#E8E8E8"); DO = "#A84300"
for k, (x, y_) in P.items():
    ax.add_patch(FancyBboxPatch((x - .85, y_ - .42), 1.7, .84, boxstyle="round,pad=.03", fc=col[k], ec="#333", lw=.9)); ax.text(x, y_, f"{nmz[k]}\n${k}(t)$", ha="center", va="center", fontsize=7)
def at(k, dx, dy): return P[k][0] + dx * W, P[k][1] + dy * G  # point on a box: dx, dy in [-1, 1], +-1 is an edge
def ar(a, b, ls="-", c="#333"): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>,head_width=.18,head_length=.4", lw=1, ls=ls, color=c, shrinkA=0, shrinkB=0, mutation_scale=11))
def tx(x, y_, s, c="k", ha="center"): ax.text(x, y_, s, ha=ha, va="center", fontsize=7, color=c)
ar((.1, 3.2), at("S", -1, 0)); tx(.55, 3.5, r"$\Lambda$")
ar(at("S", 1, 0), at("E", -1, 0), "--", OR); tx(3.75, 3.62, r"$\hat\beta SI/N$"); tx(3.75, 2.8, r"delay $\tau_1$", DO)
ar(at("S", 0, -1), at("V", 0, 1), "--", OR); tx(2.2, 2.05, r"$\hat\nu S$", ha="left"); tx(1.8, 2.05, r"delay $\tau_2$", DO, "right")
ar(at("E", 1, 0), at("I", -1, 0)); tx(6.95, 3.5, r"$\sigma_p E$")
ar(at("I", 1, 0), at("R", -1, 0)); tx(10.5, 3.5, r"$\hat\gamma I$")
ar(at("I", .5, 1), at("H", -1, 0)); tx(8.98, 4.6, r"$\hat\eta I$"); ar(at("I", .5, -1), at("Q", -1, 0)); tx(8.98, 1.8, r"$\hat\kappa I$")
ar(at("H", 1, 0), at("R", -.3, 1)); tx(12.2, 4.6, r"$\hat\gamma_H H$"); ar(at("Q", 1, 0), at("R", -.3, -1)); tx(12.2, 1.8, r"$\hat\alpha Q$")
for k, dx, up, s in (("S", 0, 1, r"$\mu S$"), ("E", 0, 1, r"$\mu E$"), ("H", 0, 1, r"$(\mu+\delta_h)H$"), ("I", -.3, -1, r"$(\mu+\delta)I$"), ("Q", 0, -1, r"$(\mu+\delta_q)Q$"), ("V", 0, -1, r"$\mu V$")):
    x, y_ = at(k, dx, up); ar((x, y_), (x, y_ + .6 * up), c=GY); tx(x + (-.15 if k == "I" else .15), y_ + .38 * up, s, GY, "right" if k == "I" else "left")
x, y_ = at("R", 1, 0); ar((x, y_), (x + .6, y_), c=GY); tx(x + .3, y_ + .3, r"$\mu R$", GY)
save(fig, "fig2_compartment.png")

# 3 simulation, set A
Y = nsfd(yA, one(vec(A)), cA, .1, 200.); t = np.arange(len(Y)) * .1
fig, a = plt.subplots(2, 4, figsize=(7, 3.3), sharex=True)
ttl = ["Susceptible $S$", "Exposed $E$", "Infected $I$", "Hospitalized $H$", "Quarantined $Q$", "Recovered $R$", "Vaccinated $V$"]
dfe = [cA[0] / (vec(A)[3] + cA[1]), 0, 0, 0, 0, 0, vec(A)[3] * cA[0] / (vec(A)[3] + cA[1]) * np.exp(-cA[1] * cA[8]) / cA[1]]
for i, x in enumerate(a.flat[:7]):
    x.plot(t, Y[:, i], color=BL); x.axhline(dfe[i], color=GY, lw=.8, ls=":"); x.set_title(ttl[i]); x.margins(.04); let(x, "abcdefg"[i])
x = a.flat[7]; x.plot(t, Y.sum(1), color=BL); x.axhline(1000, color=OR, lw=.9, ls="--"); x.set_title("Sum of compartments"); let(x, "h"); x.set_ylim(0, 1200); x.text(195, 1015, r"bound $\Lambda/\mu$", ha="right", va="bottom", fontsize=7, color="#A84300")
fig.supxlabel("Time (days)", fontsize=8); fig.supylabel("Persons", fontsize=8); save(fig, "fig3_nsfd_simulation.png")

# 4 sensitivity
s = pd.read_csv("results/sensitivity.csv").set_index("parameter"); lab = dict(beta=r"Transmission $\hat\beta$", gamma=r"Recovery $\hat\gamma$", kappa=r"Quarantine $\hat\kappa$", nu=r"Vaccination $\hat\nu$", eta=r"Hospitalization $\hat\eta$", Lambda=r"Recruitment $\Lambda$", mu=r"Mortality $\mu$", sigma_p=r"Progression $\sigma_p$", tau1=r"Delay $\tau_1$")
order = s.A.sort_values().index
fig, a = plt.subplots(1, 2, figsize=(7, 2.7), sharey=True)
for x, k, tt, l in zip(a, "AB", ("Set A (benchmark)", "Set B (dengue)"), "ab"):
    v = s.loc[order, k]; v = v.where(v.abs() > 1e-9, 0); x.barh([lab[o] for o in order], v, color=[OR if q > 0 else BL for q in v], height=.65); x.axvline(0, color="k", lw=.8)
    for i, q in enumerate(v): x.text(q + (.03 if q >= 0 else -.03), i, f"{q:+.3f}" if abs(q) >= 5e-4 else ("0" if q == 0 else f"{q:+.0e}".replace("e-0", "e-")), va="center", ha="left" if q >= 0 else "right", fontsize=7)
    x.set_xlim(-1.35, 1.35); x.set_title(tt); x.set_xlabel(r"Sensitivity index of $\mathcal{R}_0$"); let(x, l)
save(fig, "fig4_sensitivity.png")

# 5 R0 maps, set B
fig, a = plt.subplots(1, 2, figsize=(7, 2.7)); x0 = vec(B); ka = np.linspace(0, .5, 201)
r_ = np.linspace(.5, 4, 201); K0 = x0[1] + x0[4] + cB[1]; Z = r_[None] * K0 / (K0 + ka[:, None])
lv = np.arange(0, 4.01, .25)
for x, X, ZZ, xl, l in ((a[0], r_ * x0[0] / r0(x0, cB), Z, r"Transmission rate $\hat\beta$ (per day)", "a"), (a[1], np.linspace(0, 1, 201), r0(x0, cB) * (1 - np.linspace(0, 1, 201))[None] * (K0 / (K0 + ka))[:, None], r"Immunized share at the DFE, $\hat\nu/(\hat\nu+\mu)$", "b")):
    m = x.contourf(X, ka, ZZ, lv, cmap="cividis"); q = x.contour(X, ka, ZZ, [1], colors="w", linewidths=1.8); x.clabel(q, fmt={1: r"$\mathcal{R}_0=1$"}, fontsize=7); x.set_xlabel(xl); x.set_title("Quarantine and transmission" if l == "a" else "Quarantine and immunization"); let(x, l)
a[0].set_ylabel(r"Quarantine rate $\hat\kappa$ (per day)"); fig.colorbar(m, ax=a, label=r"$\mathcal{R}_0$", ticks=[0, 1, 2, 3, 4]); save(fig, "fig5_R0_surface.png")

# 6 schemes
fig, a = plt.subplots(2, 3, figsize=(7, 3.9)); 
for i, (P_, c, y0, T, hs, nm) in enumerate(((A, cA, yA, 100., (1, 2, 5), "Set A"), (B, cB, yB, 400., (1, 5, 10), "Set B"))):
    X = one(vec(P_)); ref = rk4(y0, X, c, .01, T)[:, 2]; tr = np.arange(len(ref)) * .01; top = ref.max()
    for j, (x, h) in enumerate(zip(a[i], hs)):
        let(x, "abcdef"[3 * i + j])
        x.plot(tr, ref, color="#BBBBBB", lw=3.5, label="Reference")
        for f, cc, ls, mk, n in ((euler, OR, "--", "s", "Euler"), (rk4, GR, "-.", "^", "RK4"), (nsfd, BL, "-", "o", "NSFD")):
            Yh = f(y0, X, c, float(h), T)[:, 2]; Yh = np.where(np.abs(Yh) > 1e6 * top, np.nan, Yh); th = np.arange(len(Yh)) * h
            x.plot(th, Yh, color=cc, ls=ls, marker=mk, ms=2.6, markevery=max(1, len(th) // 14), lw=1.1, label=n)
        x.set_ylim(-.35 * top, 1.45 * top); x.set_title(f"{nm}, $h={h}$ d"); x.axhline(0, color="k", lw=.5)
        if i: x.yaxis.set_major_formatter(lambda v, p: f"{v/1000:g}k" if v else "0")
    a[i, 0].set_ylabel("Infected $I$ (persons)")
fig.supxlabel("Time (days)", fontsize=8); h_, l_ = a[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, loc="outside upper center", ncols=4); save(fig, "fig6_stability.png")

# 7 phase plane and delay
fig, a = plt.subplots(1, 2, figsize=(7, 2.7))
for (S0, I0), cc, mk in zip(((900, 40), (700, 90), (500, 20), (300, 60)), (BL, OR, GR, PU), "os^D"):
    y0 = np.array([S0, 50, I0, 0, 3, 5, 2.]); Y = nsfd(y0, one(vec(A)), cA, .1, 400.); a[0].plot(Y[:, 0], Y[:, 2], color=cc); a[0].plot(S0, I0, mk, color=cc, ms=5)
a[0].plot(dfe[0], 0, "*", color="k", ms=10); a[0].annotate("disease-free\nequilibrium", (dfe[0], 0), (130, 72), fontsize=7, arrowprops=dict(arrowstyle="-", lw=.6)); a[0].set_xlabel("Susceptible $S$"); a[0].set_ylabel("Infected $I$"); a[0].set_title("Phase portrait, Set A"); let(a[0], "a")
for t1, cc, ls in ((0, GY, ":"), (5, GR, "--"), (10, BL, "-"), (15, OR, "-.")):
    c = cB.copy(); c[7] = t1; Y = nsfd(yB, one(vec(B)), c, .1, 400.); a[1].plot(np.arange(len(Y)) * .1, Y[:, 2] / 1e3, color=cc, ls=ls, label=rf"$\tau_1={t1}$ d")
a[1].legend(); a[1].set_xlabel("Time (days)"); a[1].set_ylabel("Infected $I$ (thousands)"); a[1].set_title(r"Effect of the first delay $\tau_1$, Set B"); let(a[1], "b"); save(fig, "fig7_phase.png")

# defuzzification
fig, a = plt.subplots(1, 2, figsize=(7, 2.8)); al = pd.read_csv("results/alpha_B.csv"); d = pd.read_csv("results/defuzz.csv"); d = d[d.set == "B"]
for x, k, col_, xl, l in ((a[0], "R0", "R0", r"$\mathcal{R}_0$", "a"), (a[1], "H", "Hmax", "Peak hospitalized $H_{max}$", "b")):
    x.fill_betweenx(al.alpha, al[k + "_lo"], al[k + "_hi"], color="#CFE3F2", lw=0); x.plot(al[k + "_lo"], al.alpha, color=BL); x.plot(al[k + "_hi"], al.alpha, color=BL)
    for (_, r), cc, mk in zip(d.iterrows(), (OR, GR, PU, GY, "k"), "os^DX"):
        x.plot(r[col_], .06 if mk == "X" else {"o": .30, "s": .72, "^": .58, "D": .44}[mk], mk, color=cc, ms=5.5, label=r.method if mk != "X" else r"Defuzzified after $\alpha$-cut propagation")
    x.set_xlabel(xl); x.set_ylim(0, 1.03); x.set_title("Basic reproduction number" if l == "a" else "Peak number hospitalized"); let(x, l)
a[1].set_xscale("symlog", linthresh=10); a[1].set_xlim(0, 2.5e4); a[1].minorticks_off(); a[1].set_xticks([0, 10, 100, 1000, 10000], ["0", "10", "100", "1k", "10k"]); a[0].set_ylabel(r"$\alpha$ level"); h_, l_ = a[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="outside upper center", ncols=3); save(fig, "fig8_defuzz.png")

# San Juan: phase TFNs
sj = json.load(open("results/sanjuan.json")); T_ = pd.read_csv("results/sj_tfn.csv"); f = pd.read_csv("results/sj_forecasts.csv")
fig, a = plt.subplots(1, 2, figsize=(7, 2.6), width_ratios=[1, 1.15]); cm = plt.get_cmap("viridis")
for k, r in T_.iterrows():
    a[0].plot([r.l, r.m, r.n], [k, k + .85, k], color=cm(k / 6.5)); a[0].fill([r.l, r.m, r.n], [k, k + .85, k], color=cm(k / 6.5), alpha=.35, lw=0)
a[0].set_yticks(range(6), [f"$t_{k+1}$" for k in range(6)]); a[0].set_ylabel("Season phase"); a[0].set_xlabel(r"Effective transmission rate (per day)"); a[0].set_xticks([.15, .2, .25, .3, .35]); a[0].set_title("Fuzzy transmission rate by phase"); let(a[0], "a")
e = [0, 9, 18, 27, 36, 44, 52]
for k, r in T_.iterrows(): a[1].fill_between([e[k], e[k + 1]], r.R_l, r.R_n, color="#CFE3F2", lw=0, label="Support of the TFN" if k == 0 else None); a[1].plot([e[k], e[k + 1]], [r.R_centroid] * 2, color=BL, lw=2, label="Centroid" if k == 0 else None)
a[1].axhline(1, color=GY, ls=":", lw=1); a[1].set_xlabel("Season week"); a[1].set_ylabel(r"Effective reproduction number"); a[1].legend(loc="upper right"); a[1].set_ylim(.55, 1.75); a[1].set_title("Effective reproduction number by phase"); let(a[1], "b"); save(fig, "fig9_phase_tfn.png")

# San Juan forecasts
g_ = f[f.h == 4].reset_index(drop=True); ac = pd.read_csv("results/sj_accuracy.csv")
fig = plt.figure(figsize=(7, 4.4)); gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1]); x = fig.add_subplot(gs[0, :])
w = np.arange(len(g_)); x.fill_between(w, g_.dyn_lo, g_.dyn_hi, color="#CFE3F2", lw=0, label="DFSS envelope"); x.plot(w, g_.obs, "o", color="k", ms=2.2, label="Observed"); x.plot(w, g_.dyn, color=BL, label="DFSS centroid, 4 weeks ahead")
st = np.r_[0, np.flatnonzero(g_.season.values[1:] != g_.season.values[:-1]) + 1]; x.set_xticks(st, g_.season[st]); x.set_ylabel("Cases per week"); x.set_xlabel("Test season (tick at its start)"); x.legend(loc="upper left", ncols=3); x.set_ylim(0, max(g_.dyn_hi.max(), g_.obs.max()) * 1.2); x.set_title("Observed cases and four-week-ahead forecasts"); let(x, "a")
b = fig.add_subplot(gs[1, 0]); nmx = dict(dyn=("DFSS (phase-indexed)", BL, "o", "-"), stat=("Static fuzzy soft set", OR, "s", "--"), persist=("Last observed value", GR, "^", "-."), seasonal=("Seasonal median", GY, "D", ":"))
for j, (k, (n, cc, mk, ls)) in enumerate(nmx.items()):
    q = ac[ac.method == k]; xx = np.arange(4) + (j - 1.5) * .09; b.errorbar(xx, q.logMAE, [q.logMAE - q.lo, q.hi - q.logMAE], color=cc, marker=mk, ls=ls, ms=4, lw=1, elinewidth=.8, label=n)
b.set_xticks(range(4), ["1", "2", "4", "8"]); b.set_xlabel("Weeks ahead"); b.set_ylabel("Mean abs. error, log(1+cases)"); b.set_ylim(0, 1.4); b.set_title("Error by forecast horizon"); let(b, "b")
hh, ll = b.get_legend_handles_labels(); c = fig.add_subplot(gs[1, 1]); se = pd.read_csv("results/sj_by_season.csv")
for j, (k, (n, cc, mk, ls)) in enumerate(nmx.items()): c.plot(np.arange(4) + (j - 1.5) * .09, se[k], mk, color=cc, ms=4.5)
c.set_xticks(range(4), se.season); c.set_ylabel("Error at 4 weeks"); c.set_xlabel("Test season"); c.set_ylim(0, 1.5); c.set_title("Error at four weeks by season"); let(c, "c"); fig.legend(hh, ll, loc="outside lower center", ncols=4); save(fig, "fig10_forecast.png")

# risk
q = pd.read_csv("results/sj_scores.csv"); q = q[q.test].reset_index(drop=True); rk = pd.read_csv("results/sj_risk.csv"); rk = rk[rk.part == "test"].reset_index(drop=True)
wts, th = sj["exploratory_weights"], sj["exploratory_thresholds"]; act = q.e1.notna(); ww = np.c_[np.where(act, wts[0], 0), np.full(len(q), wts[1]), np.full(len(q), wts[2])]
S = (np.c_[q.e1.fillna(0), q.e2, q.e3] * ww).sum(1) / ww.sum(1); q["S"] = S
fig, a = plt.subplots(1, 2, figsize=(7, 3), width_ratios=[1.35, 1]); x = a[0]; cc4 = ["#B9D7EA", "#6FA8CF", "#E39A5B", "#A3123A"]; mk4 = "osD^"; nm4 = ["Low", "Moderate", "High", "Critical"]
for k in range(4): m = q.true == k; x.plot(np.flatnonzero(m), S[m], mk4[k], color=cc4[k], ms=3.6, mec="#333", mew=.3, label=nm4[k])
for i, t_ in enumerate(th): x.hlines(t_, 0, len(q), color="k", lw=.7, ls="--"); x.text(len(q) + 3, t_, rf"$\theta_{i+1}$", va="center", fontsize=7)
x.set_xlabel("Week of the test period"); x.set_ylabel(r"Risk score $\mathcal{S}_t$"); x.set_ylim(-.03, 1.05); x.legend(title="Observed class, next 4 weeks", title_fontsize=7, ncols=4, loc="upper center", bbox_to_anchor=(.5, -.16), columnspacing=.8, handletextpad=.1); x.set_title("Risk score and observed class"); let(x, "a")
b = a[1]; o = [4, 3, 0, 1, 2, 5][::1]; nmr = {"DFSS, submitted thresholds": "Equal weights,\njudged thresholds", "DFSS, calibrated thresholds": "Equal weights,\ncalibrated thresholds", "Persistence class": "Current class\n(persistence)", "Seasonal class": "Seasonal class", "Exploratory: calibrated weights and thresholds": "Calibrated weights\nand thresholds*", "Exploratory: class of the DFSS forecast": "Class of DFSS\nforecast*"}
rk = rk.set_index("classifier").loc[["Seasonal class", "DFSS, submitted thresholds", "DFSS, calibrated thresholds", "Persistence class", "Exploratory: calibrated weights and thresholds", "Exploratory: class of the DFSS forecast"]]
colr = [GY, OR, OR, GR, BL, BL]
for i, (n, r) in enumerate(rk.iterrows()): b.errorbar(r.QWK, i, xerr=[[r.QWK - r.lo], [r.hi - r.QWK]], fmt="o", color=colr[i], ms=5, lw=1.2)
b.set_yticks(range(6), [nmr[n] for n in rk.index]); b.set_xlim(0, 1.03); b.set_xlabel("Weighted kappa, test seasons (95% CI)"); b.set_title("Performance of the classifiers"); let(b, "b"); save(fig, "fig11_risk.png")

# interventions
g_ = pd.read_csv("results/grid.csv"); fig, a = plt.subplots(2, 2, figsize=(7, 5.2)); from matplotlib.colors import LogNorm
for x, k, tt, l, fm in ((a[0, 0], "Hmax", "Peak hospitalized (persons)", "a", lambda v: f"{v/1000:.1f}k" if v >= 1000 else f"{v:.0f}"), (a[0, 1], "attack", "Infected share of the population (%)", "b", lambda v: f"{100*v:.0f}" if v >= .0995 else f"{100*v:.1f}")):
    M = g_.pivot(index="nu", columns="kappa", values=k); im = x.imshow(M, cmap="cividis", norm=LogNorm(M.values.min(), M.values.max()), aspect="auto", origin="lower")
    for i in range(5):
        for j in range(5): v = M.values[i, j]; q_ = im.norm(v); x.text(j, i, fm(v), ha="center", va="center", fontsize=7, color="w" if q_ < .5 else "k")
    x.set_xticks(range(5), [f"{v:g}" for v in M.columns]); x.set_yticks(range(5), [f"{100*v:g}" for v in M.index]); x.set_xlabel(r"Quarantine rate $\hat\kappa$ (per day)"); x.set_title(tt); let(x, l); x.spines[:].set_visible(False)
a[0, 0].set_ylabel(r"Vaccination rate $\hat\nu$ (% per day)")
t = np.arange(365); x = a[1, 0]
for n, lb, cc, ls in (("No_intervention", "No intervention", GY, "-"), ("Vaccination_only", "Vaccination only, 0.25%/day", GR, "-."), ("Isolation_only", "Quarantine only, 0.1/day", PU, ":"), ("Triggered_delay", "Triggered, 4-week delay", OR, "--"), ("Triggered_by_Algorithm_1", "Triggered by Algorithm 1", BL, "-")): x.plot(t, np.load(f"results/traj_{n}.npy")[:365, 3], color=cc, ls=ls, label=lb)
x.set_xlabel("Time (days)"); x.set_ylabel("Hospitalized $H$ (persons)"); x.set_ylim(0, 2500); x.legend(loc="upper right", fontsize=7); x.set_title("Hospitalized under selected strategies"); let(x, "c")
x = a[1, 1]; tl = pd.read_csv("results/triggered_timeline.csv"); 
for k in range(4): m = tl.cls == k; x.bar(tl.week[m], tl.score[m].fillna(0) + .012, width=1, color=cc4[k], label=nm4[k])
for i, t_ in enumerate(th): x.hlines(t_, -.5, 52, color="k", lw=.7, ls="--"); x.text(53, t_, rf"$\theta_{i+1}$", va="center", fontsize=7)
x.set_xlabel("Week"); x.set_ylabel(r"Risk score $\mathcal{S}_t$"); x.set_ylim(0, 1.05); x.legend(loc="upper right", fontsize=7); x.set_title("Weekly score and class, triggered strategy"); let(x, "d"); save(fig, "fig12_interventions.png")
